/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

import edu.duke.cs.osprey.gpu.cuda.Gpu;
import java.math.BigInteger;
import java.util.*;
import static edu.duke.cs.osprey.packstar.beak.BeakModel.*;
import static edu.duke.cs.osprey.packstar.beak.BeakCuda.*;
import static edu.duke.cs.osprey.packstar.beak.BeakPlan.*;

/** One worker per GPU. No CUDA initialization during capacity planning. */
final class BeakRuntime implements AutoCloseable {
    static final double NEG = Double.NEGATIVE_INFINITY;
    final BeakModel model;
    final BeakPrecision precision;
    final Gpu device;
    final BeakPlan plans = new BeakPlan();
    BeakCuda cuda;
    BeakWave wave;
    long folds,small,groups,shared,hits,evictions,packNs,foldNs;
    int hotEnd,tempEnd;
    BigInteger executed=BigInteger.ZERO;
    final Map<Local,Integer> hot=new HashMap<>(),current=new HashMap<>();

    BeakRuntime(BeakModel model, Gpu device) {
        this(model, device, BeakPrecision.configured());
    }

    BeakRuntime(BeakModel model, Gpu device, BeakPrecision precision) {
        this.precision = precision;
        this.model = model;
        this.device = device;
    }
    static double add(double a, double b) {
        if (a == NEG || b == NEG) return Math.max(a, b);
        return Math.max(a, b) + Math.log1p(Math.exp(-Math.abs(a-b)));
    }
    record Request(int state, int[] seq, BigInteger block, long target) {}
    // A local energy depends on its own ordered axes and ALL folded axes.
    // A position and its AA identify the actual ordered RC list in this model.
    record Local(int state,Key axes,Key fixed,Range range) {}
    final class Task {
        final Request req;
        final State st;
        final int[][] rows;
        final int[] active,fixed;
        final Layout layout;
        Tile tile;
        double constant,value;
        int mo,ko,ho,meta;
        Task(Request r) {
            req=r;st=model.states[r.state];rows=st.rows(r.seq);
            int[] a=new int[rows.length],f=new int[rows.length];
            int n=0,nf=0;
            for(int i=0;i<rows.length;i++) {
                if(rows[i].length==1)f[nf++]=i;
                else if(!changed(i))a[n++]=i;
            }
            int background=n;
            for(int i=0;i<rows.length;i++)if(rows[i].length>1 && changed(i))a[n++]=i;
            fixed=Arrays.copyOf(f,nf);active=Arrays.copyOf(a,n);
            int[] dims=new int[n];meta=4*D;
            for(int i=0;i<n;i++){
                dims[i]=rows[a[i]].length;
                meta=Math.addExact(meta,Math.multiplyExact(3,dims[i]+1));
            }
            if(meta>META)throw new IllegalArgumentException("BEAK descriptor too large");
            layout=plans.get(dims,n-background,r.target);
        }
        boolean changed(int p) { int g=st.global[p];return req.seq[g]!=0; }
        void fold() {
            tile=layout.tile(req.block);
            double e=0;
            for(int i=0;i<fixed.length;i++) {
                int p=fixed[i],r=rows[p][0];
                e=precision.plus(e,st.matrix.getOneBody(p,r));
                for(int j=0;j<i;j++) {
                    int q=fixed[j];e=precision.plus(e,st.matrix.getPairwise(p,r,q,rows[q][0]));
                }
            }
            constant=precision.plus(precision.weight(st.matrix.getConstTerm()), precision.weight(e));
            folds+=fixed.length;
        }
        double unary(int p,int r) {
            double e=precision.cast(st.matrix.getOneBody(p,r));
            for(int q:fixed)e=precision.plus(e,st.matrix.getPairwise(p,r,q,rows[q][0]));
            return e;
        }
        double tiny() {
            if(active.length==0)return constant;
            double z=NEG;
            int p=active[0];
            for(int r:rows[p]) {
                double u=unary(p,r);
                if(active.length==1)z=precision.logAdd(z,precision.weight(u));
                else {
                    int q=active[1];
                    for (int t : rows[q]) {
                        double e = precision.plus(precision.plus(u, unary(q,t)), st.matrix.getPairwise(p,r,q,t));
                        z = precision.logAdd(z, precision.weight(e));
                    }
                }
            }
            return precision.plus(z,constant);
        }
        // Reference backend also consumes bounded rectangles. Decode the
        // wide origin once per side and advance locally with a carry.
        double cpu() {
            int[] rc = new int[rows.length];
            int[] left = side(true), right = side(false);
            int[] l = digits(left, tile.m().start()), r = digits(right, tile.k().start());
            double z = NEG;
            for (int i = 0; i < m(); i++) {
                if (Thread.currentThread().isInterrupted()) throw new java.util.concurrent.CancellationException();
                for (int a = 0; a < left.length; a++) rc[left[a]] = rows[left[a]][l[a]];
                int[] col = r.clone();
                for (int j = 0; j < k(); j++) {
                    for (int a = 0; a < right.length; a++) rc[right[a]] = rows[right[a]][col[a]];
                    double e = 0;
                    for (int a = 0; a < active.length; a++) {
                        int p = active[a];
                        e = precision.plus(e,unary(p,rc[p]));
                        for (int b = 0; b < a; b++) {
                            int q = active[b];
                            e = precision.plus(e,st.matrix.getPairwise(p,rc[p],q,rc[q]));
                        }
                    }
                    z = precision.logAdd(z,precision.weight(e));
                    advance(right,col);
                }
                advance(left,l);
            }
            return precision.plus(constant,z);
        }
        int[] digits(int[] axes, BigInteger start) {
            int[] digits = new int[axes.length];
            for (int i = axes.length-1; i >= 0; i--) {
                var qr = start.divideAndRemainder(BigInteger.valueOf(rows[axes[i]].length));
                digits[i] = qr[1].intValueExact();
                start = qr[0];
            }
            return digits;
        }
        void advance(int[] axes, int[] digits) {
            for (int i = axes.length-1; i >= 0; i--) {
                if (++digits[i] < rows[axes[i]].length) break;
                digits[i] = 0;
            }
        }
        Key projection(int[] positions) {
            int[] key=new int[positions.length*2];
            int i=0;
            for(int p:positions){key[i++]=p;key[i++]=req.seq[st.global[p]];}
            return new Key(key);
        }
        int[] side(boolean left) {
            int[] out=new int[left?nm():nk()];
            for(int i=0,j=0;i<active.length;i++)if(layout.left().get(i)==left)out[j++]=active[i];
            return out;
        }
        int nm(){return layout.left().cardinality();}
        int nk(){return active.length-nm();}
        int m(){return tile.m().length();}
        int k(){return tile.k().length();}
        int need(){return slots(nm(),m())+slots(nk(),k());}
    }
    int resolve(Task task,boolean left) {
        int[] axes=task.side(left);
        Range range=left?task.tile.m():task.tile.k();
        int s=task.req.state,rows=range.length(),size=slots(axes.length,rows);
        Local key=new Local(s,task.projection(axes),task.projection(task.fixed),range);
        Integer loc=current.get(key);
        if(loc!=null){shared++;return loc;}
        loc=hot.get(key);
        if(loc!=null){hits++;current.put(key,loc);return loc;}
        if(size<=HOT/2 && hotEnd+size<=HOT) {
            loc=hotEnd;hotEnd+=size;hot.put(key,loc);
        } else {
            loc=HOT+tempEnd;tempEnd+=size;
        }
        current.put(key,loc);
        int t=wave.descriptor(0,(rows+CTA-1)/CTA),start=wave.axis;
        int[] w=wave.words;
        w[t+1]=loc;w[t+2]=rows;w[t+3]=axes.length;
        w[t+4]=cuda.base[s];w[t+5]=cuda.stride[s];w[t+6]=start;
        wave.axis+=3*axes.length;
        BigInteger origin=range.start();
        for(int i=axes.length-1;i>=0;i--) {
            int p=axes[i],d=task.rows[p].length,off=start+3*i;
            var qr=origin.divideAndRemainder(BigInteger.valueOf(d));
            origin=qr[0];w[off]=d;w[off+1]=qr[1].intValueExact();w[off+2]=wave.axis;
            for(int rc:task.rows[p]){
                double u = task.unary(p,rc);
                long bits = precision == BeakPrecision.FP32
                    ? Integer.toUnsignedLong(Float.floatToRawIntBits((float)u))
                    : Double.doubleToRawLongBits(u);
                w[wave.axis++]=cuda.ids[s][p]+rc;
                w[wave.axis++]=(int)bits;w[wave.axis++]=(int)(bits>>>32);
            }
        }
        if(origin.signum()!=0)throw new IllegalStateException("nonlocal block origin");
        return loc;
    }
    void launch(List<Task> group) throws Exception {
        if(group.isEmpty())return;
        if(cuda==null) {
            cuda=new BeakCuda(model,device,precision);
            wave=new BeakWave(cuda);
        }
        var previous=cuda.attach();
        try {
            long start=System.nanoTime();
            if(hotEnd>=HOT*7/8){evictions+=hot.size();hot.clear();hotEnd=0;}
            tempEnd=0;current.clear();wave.reset(group.size());
            int h=0;
            for(Task t:group) {
                t.mo=resolve(t,true);t.ko=resolve(t,false);t.ho=h;h+=t.m();
            }
            if(tempEnd>TEMP || h>TEMP)throw new IllegalStateException("BEAK workspace overflow");
            for(int b=0;b<2;b++)for(Task t:group)if((t.k()<=32)==(b==0))
                wave.message(t.req.state,0,t.m(),t.k(),t.nm(),t.nk(),t.mo,t.ko,t.ho);
            int partial=group.size();
            for(int i=0;i<group.size();i++) {
                Task t=group.get(i);
                partial=wave.root(i,t.m(),t.mo,t.ho,0,0,partial);
            }
            wave.collapse(group.size(),partial);
            packNs+=System.nanoTime()-start;
            wave.launch(cuda.demand);cuda.demand.complete();
            double[] values=cuda.demand.read(group.size());
            for(int i=0;i<group.size();i++) {
                Task t=group.get(i);t.value=precision.plus(values[i],t.constant);
            }
            groups++;
        } finally {BeakCuda.restore(previous);}
    }
    double[] execute(List<Request> requests) throws Exception {
        List<Task> group=new ArrayList<>(),tasks=new ArrayList<>();
        int slots=0,meta=0,h=0;
        for(Request req:requests) {
            Task t=new Task(req);tasks.add(t);
            long begin=System.nanoTime();
            t.fold();
            if(t.constant==NEG || t.active.length<=2 && t.layout.blocks().equals(BigInteger.ONE)
                    && t.tile.work()<=65536) {
                t.value=t.constant==NEG?NEG:t.tiny();small++;
                foldNs+=System.nanoTime()-begin;continue;
            }
            foldNs+=System.nanoTime()-begin;
            if (device == null) { t.value = t.cpu(); continue; }
            if(group.size()==MAX_STATES || slots+t.need()>TEMP || meta+t.meta>META || h+t.m()>TEMP) {
                launch(group);group.clear();slots=meta=h=0;
            }
            slots+=t.need();meta+=t.meta;h+=t.m();group.add(t);
        }
        launch(group);
        double[] result=new double[tasks.size()];
        for(int i=0;i<tasks.size();i++) {
            Task t=tasks.get(i);
            if(!Double.isFinite(t.value) && t.value!=NEG)throw new ArithmeticException("invalid BEAK state");
            executed=executed.add(BigInteger.valueOf(t.tile.work()));
            result[i]=t.value;
        }
        return result;
    }
    Map<String,Object> report() {
        var out=new LinkedHashMap<String,Object>();
        out.put("backend",(device == null ? "CPU " : "CUDA ") + precision.name());
        out.put("cartesian_terms",executed);out.put("plan_hits",plans.hits);out.put("plan_builds",plans.builds);
        out.put("heap_builds",plans.heapBuilds);out.put("planning_ns",plans.planNs);
        out.put("folded_positions",folds);out.put("tiny_states",small);out.put("fold_ns",foldNs);
        out.put("pack_ns",packNs);out.put("device_groups",groups);
        out.put("energy_shared",shared);out.put("energy_hits",hits);out.put("energy_evictions",evictions);
        if(cuda!=null)out.put("cuda",cuda.report());
        return out;
    }
    public void close(){if(cuda!=null)cuda.close();}
}
