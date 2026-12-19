/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

import jcuda.Pointer;
import jcuda.driver.*;
import edu.duke.cs.osprey.gpu.cuda.Context;
import edu.duke.cs.osprey.gpu.cuda.Gpu;
import java.util.*;
import static jcuda.driver.JCudaDriver.*;

/** Persistent factor tables and bounded per-device buffers. */
final class BeakCuda implements AutoCloseable {
    static final int D=32, CTA=256, TILE=4096, MAX_STATES=96;
    static final int HOT=1<<21, TEMP=1<<24;
    static final int META=65536, OUTPUT=8192;
    static final String[] NAMES={"beak_energy","beak_warp","beak_block","beak_root","beak_collapse"};

    final Context owned;
    final BeakPrecision precision;
    long probeNs,freeBytes,factorUploadNs;
    final CUmodule module;
    final CUfunction[] funcs=new CUfunction[NAMES.length];
    final List<CUdeviceptr> buffers=new ArrayList<>();
    final int[] stride=new int[3],base=new int[3];
    final int[][] ids=new int[3][];
    final CUdeviceptr factor,energy,messages;
    final Queue demand;
    final Pointer invRT;
    long bytes,uploadBytes,downloadBytes,initNs;
    boolean closed;

    CUdeviceptr allocate(long n) {
        if(n<=0 || bytes+n>(1L<<30))throw new IllegalArgumentException("BEAK device workspace exceeds 1 GiB");
        CUdeviceptr v=new CUdeviceptr();
        cuMemAlloc(v,n); buffers.add(v); bytes+=n;
        return v;
    }
    CUcontext attach() {
        CUcontext old=new CUcontext(); cuCtxGetCurrent(old);
        owned.attachCurrentThread();
        return old;
    }
    static Pointer integer(int i) { return Pointer.to(new int[]{i}); }
    static void restore(CUcontext old) { cuCtxSetCurrent(old); }

    BeakCuda(BeakModel model, Gpu device, BeakPrecision precision) throws Exception {
        this.precision = precision;
        long start=System.nanoTime();
        invRT = precision == BeakPrecision.FP32 ? Pointer.to(new float[]{1f/(float)BeakModel.RT})
                                                : Pointer.to(new double[]{1/BeakModel.RT});
        CUcontext old=new CUcontext();
        cuCtxGetCurrent(old);
        owned=new Context(device);
        try {
            long probe=System.nanoTime();
            long[] free={0},total={0};
            cuMemGetInfo(free,total);freeBytes=free[0];probeNs=System.nanoTime()-probe;
            if(freeBytes<(1L<<30)+Math.max(512L<<20,total[0]/10))
                throw new IllegalStateException("insufficient CUDA memory including headroom: "+freeBytes);
            module=owned.getKernel(precision.module);
            for(int i=0;i<funcs.length;i++) {
                funcs[i]=new CUfunction(); cuModuleGetFunction(funcs[i],module,NAMES[i]);
            }
            long count=0;
            for(int s=0;s<3;s++) {
                var st=model.states[s];
                ids[s]=new int[st.global.length]; base[s]=Math.toIntExact(count);
                for(int p=0;p<st.global.length;p++) {
                    ids[s][p]=stride[s]; stride[s]+=st.matrix.getNumConfAtPos(p);
                }
                if(stride[s]>65535)throw new IllegalArgumentException("unsupported state domain");
                count+=(long)stride[s]*stride[s];
            }
            if(count>16L*1024*1024)throw new IllegalArgumentException("unsupported factor footprint");
            float[] single = precision == BeakPrecision.FP32 ? new float[(int)count] : null;
            double[] packed = precision == BeakPrecision.FP64 ? new double[(int)count] : null;
            for(int s=0;s<3;s++) {
                var st=model.states[s];
                for(int p=0;p<st.global.length;p++)for(int r=0;r<st.matrix.getNumConfAtPos(p);r++) {
                    int a=ids[s][p]+r,row=base[s]+a*stride[s];
                    if (single != null) single[row+a]=st.matrix.getOneBody(p,r).floatValue();
                    else packed[row+a]=st.matrix.getOneBody(p,r);
                    for(int q=0;q<p;q++)for(int t=0;t<st.matrix.getNumConfAtPos(q);t++) {
                        int b=ids[s][q]+t;
                        int other = base[s]+b*stride[s]+a;
                        if (single != null) single[row+b] = single[other] = st.matrix.getPairwise(p,r,q,t).floatValue();
                        else packed[row+b] = packed[other] = st.matrix.getPairwise(p,r,q,t);
                    }
                }
            }
            long transfer=System.nanoTime();
            long size = count * precision.bytes;
            factor = allocate(size);
            cuMemcpyHtoD(factor, single != null ? Pointer.to(single) : Pointer.to(packed), size);
            uploadBytes += size;
            factorUploadNs=System.nanoTime()-transfer;
            energy=allocate(32L*(HOT+TEMP)); messages=allocate((long)precision.bytes*TEMP);
            demand=new Queue();
        } catch(Exception | Error error) {
            owned.cleanup();
            throw error;
        } finally { restore(old); }
        initNs=System.nanoTime()-start;
    }

    final class Queue {
        final CUstream stream=new CUstream();
        final CUdeviceptr meta=allocate(4L*META),result=allocate((long)precision.bytes*OUTPUT);
        final CUevent[] stamps=new CUevent[NAMES.length+1];
        final int[] stages=new int[NAMES.length];
        final long[] launches=new long[NAMES.length],blocks=new long[NAMES.length],tasks=new long[NAMES.length];
        final double[] gpuMs=new double[NAMES.length];
        int stage,priority;
        long uploads,uploadNs,enqueueNs,waitNs,readNs,batches;
        boolean pending;
        Queue() {
            int[] low=new int[1],high=new int[1];
            cuCtxGetStreamPriorityRange(low,high);
            priority=high[0];
            cuStreamCreateWithPriority(stream,CUstream_flags.CU_STREAM_NON_BLOCKING,priority);
            for(int i=0;i<stamps.length;i++) {
                stamps[i]=new CUevent(); cuEventCreate(stamps[i],CUevent_flags.CU_EVENT_DEFAULT);
            }
        }
        void begin(int[] words,int length) {
            if(pending || length>META)throw new IllegalStateException("busy queue or descriptor overflow");
            long start=System.nanoTime();
            cuMemcpyHtoD(meta,Pointer.to(words),4L*length);
            uploads+=4L*length; uploadBytes+=4L*length; uploadNs+=System.nanoTime()-start;
            stage=0; batches++; pending=true;
            cuEventRecord(stamps[0],stream);
        }
        void launch(int type,int start,int count,int grid,int limit) {
            if(count==0)return;
            if(grid<1 || limit<1) throw new IllegalStateException("empty CUDA group");
            long before=System.nanoTime();
            for(int offset=0;offset<grid;) {
                int chunk=Math.min(grid-offset,limit);
                Pointer p=Pointer.to(meta),s=integer(start),c=integer(count),o=integer(offset);
                Pointer args=switch(type) {
                    case 0 -> Pointer.to(p,s,c,o,Pointer.to(factor),Pointer.to(energy));
                    case 1,2 -> Pointer.to(p,s,c,o,Pointer.to(factor),Pointer.to(energy),Pointer.to(messages),invRT);
                    case 3 -> Pointer.to(p,s,c,o,Pointer.to(energy),Pointer.to(messages),Pointer.to(result),invRT);
                    case 4 -> Pointer.to(p,s,c,o,Pointer.to(result));
                    default -> throw new AssertionError();
                };
                cuLaunchKernel(funcs[type],chunk,1,1,CTA,1,1,0,stream,args,null);
                launches[type]++; blocks[type]+=chunk; offset+=chunk;
            }
            tasks[type]+=count;
            stages[stage]=type; cuEventRecord(stamps[++stage],stream);
            enqueueNs+=System.nanoTime()-before;
        }
        void complete() {
            if(!pending)return;
            long start=System.nanoTime();
            cuStreamSynchronize(stream);
            waitNs+=System.nanoTime()-start;
            float[] millis=new float[1];
            for(int i=0;i<stage;i++) {
                cuEventElapsedTime(millis,stamps[i],stamps[i+1]);
                gpuMs[stages[i]]+=millis[0];
            }
            pending=false;
        }
        double[] read(int n) {
            if(pending || n>OUTPUT)throw new IllegalStateException("results not ready");
            long start=System.nanoTime(); double[] out=new double[n];
            long size = (long)precision.bytes*n;
            if (precision == BeakPrecision.FP32) {
                float[] values = new float[n];
                cuMemcpyDtoH(Pointer.to(values),result,size);
                for (int i=0; i<n; i++) out[i]=values[i];
            } else cuMemcpyDtoH(Pointer.to(out),result,size);
            downloadBytes+=size; readNs+=System.nanoTime()-start;
            return out;
        }
        Map<String,Object> report() {
            var m=new LinkedHashMap<String,Object>();
            m.put("waves",batches); m.put("priority",priority); m.put("upload_bytes",uploads);
            m.put("upload_ns",uploadNs); m.put("enqueue_ns",enqueueNs); m.put("wait_ns",waitNs); m.put("read_ns",readNs);
            for(int i=0;i<NAMES.length;i++)m.put(NAMES[i],Map.of("launches",launches[i],"blocks",blocks[i],
                    "tasks",tasks[i],"gpu_ms",gpuMs[i]));
            return m;
        }
        void close() {
            complete();
            for(CUevent t:stamps)cuEventDestroy(t);
            cuStreamDestroy(stream);
        }
    }
    Map<String,Object> report() {
        var m=new LinkedHashMap<String,Object>();
        m.put("kernel_module", precision.module);
        m.put("scalar_bytes", precision.bytes);
        m.put("init_ns",initNs); m.put("bytes",bytes);
        m.put("probe_ns",probeNs);m.put("free_bytes",freeBytes);m.put("factor_upload_ns",factorUploadNs);
        m.put("upload_bytes",uploadBytes); m.put("download_bytes",downloadBytes);
        m.put("mandatory",demand.report());
        return m;
    }
    @Override public void close() {
        if(closed)return;
        CUcontext old=attach();
        try {
            demand.close();
            for(var b:buffers)cuMemFree(b);
            closed=true;
        } finally { owned.cleanup();restore(old); }
    }
}
