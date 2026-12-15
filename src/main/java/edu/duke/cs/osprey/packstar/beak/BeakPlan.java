/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

import java.math.BigInteger;
import java.util.*;
import static java.math.BigInteger.*;
import static edu.duke.cs.osprey.packstar.beak.BeakModel.Key;

/** Exact Cartesian capacity before a native root or device table is constructed.
 * A complete pair graph with a scalar root needs no persistent M message. */
final class BeakPlan {
    static BigInteger ceil(BigInteger n,BigInteger d) { return n.add(d).subtract(ONE).divide(d); }
    static int slots(int axes,int n) { return Math.toIntExact(((8L+2L*axes)*n+31)/32); }
    static final int MAX_N = 11;
    static int sideLimit(int n) {
        // Even the largest two simultaneous assignment buffers fit TEMP.
        return Math.min(1<<22,BeakCuda.TEMP*16/(8+2*n));
    }
    record Range(BigInteger start,int length) {}
    record Tile(Range m,Range k) {
        long work(){return (long)m.length*k.length;}
    }
    record Layout(BitSet left,BigInteger m,BigInteger k,int tm,int tk,BigInteger blocks,int n) {
        BigInteger volume(){return m.multiply(k);}
        int cross(){return left.cardinality()*(n-left.cardinality());}
        Tile tile(BigInteger i) {
            if(i.signum()<0 || i.compareTo(blocks)>=0)throw new IllegalArgumentException("block outside state");
            var pos=i.divideAndRemainder(ceil(k,valueOf(tk)));
            return new Tile(range(pos[0],m,tm),range(pos[1],k,tk));
        }
        static Range range(BigInteger index,BigInteger length,int step) {
            BigInteger start=index.multiply(valueOf(step));
            return new Range(start,length.subtract(start).min(valueOf(step)).intValueExact());
        }
        List<Object> describe() {
            return List.of(volume(),blocks,m,k,tm,tk,cross(),n);
        }
    }
    record Shape(Key dims,int changed,long target) {}
    final Map<Integer,Builder> heaps=new HashMap<>();
    final Map<Shape,Layout> layouts=new LinkedHashMap<>(256,.75f,true) {
        protected boolean removeEldestEntry(Map.Entry<Shape,Layout> e){return size()>65536;}
    };
    long hits,builds,heapBuilds,planNs;
    Layout get(int[] dims,int changed,long target) {
        if (changed < 0 || changed > dims.length || dims.length > 62 || Arrays.stream(dims).anyMatch(x -> x < 1))
            throw new IllegalArgumentException("Unsupported active dimensions");
        if(target<1)throw new IllegalArgumentException("positive block limit required");
        Shape key=new Shape(new Key(dims),changed,target);
        Layout layout=layouts.get(key);
        if(layout!=null){hits++;return layout;}
        long start=System.nanoTime();
        layout=build(dims,changed,target);
        layouts.put(key,layout);builds++;planNs+=System.nanoTime()-start;
        return layout;
    }
    private Layout build(int[] d,int changed,long target) {
        int n=d.length;
        BitSet left=new BitSet(n);
        BigInteger volume=ONE;
        for(int count:d)volume=volume.multiply(valueOf(count));
        if(n<=2 && volume.compareTo(valueOf(65536))<=0 && volume.compareTo(valueOf(target))<=0) {
            left.set(0,n);
            return new Layout(left,volume,ONE,volume.intValueExact(),1,ONE,n);
        }
        // Put the unchanged part of an initialization pair on the same side
        // across identities. Move background axes to K for very long M tails.
        if(changed>0 && changed<=2 && changed<n) {
            left.set(0,n-changed);
        } else if(n>=3 && n<=MAX_N && volume.bitLength()<63) {
            var shape=heaps.computeIfAbsent(n,Builder::complete).build(d);
            heapBuilds++;
            if(shape!=null)left=BitSet.valueOf(new long[]{shape});
        }
        if(left.isEmpty()) {
            // No global edge mask or exponential volume table for wide graphs.
            left.set(0,Math.max(1,n-1));
        }
        BigInteger m=ONE;
        for(int i=left.nextSetBit(0);i>=0;i=left.nextSetBit(i+1))m=m.multiply(valueOf(d[i]));
        BigInteger k=volume.divide(m);
        if(k.compareTo(m)>0 && m.compareTo(valueOf(1024))<0 && changed==0) {
            left.flip(0,n);
            BigInteger tmp=m;m=k;k=tmp;
        }
        while(left.cardinality()>1 && m.compareTo(valueOf(sideLimit(left.cardinality())))>0 &&
                k.compareTo(valueOf(16384))<0) {
            int i=left.length()-1;
            left.clear(i);m=m.divide(valueOf(d[i]));k=k.multiply(valueOf(d[i]));
        }
        int nm=left.cardinality(),nk=n-nm;
        int tk=k.min(valueOf(Math.min(target,sideLimit(nk)))).intValueExact();
        int tm=m.min(valueOf(Math.min(target/tk,sideLimit(nm)))).intValueExact();
        BigInteger blocks=ceil(m,valueOf(tm)).multiply(ceil(k,valueOf(tk)));
        return new Layout(left,m,k,tm,tk,blocks,n);
    }
    /** Reusable per-search heap, at most 55 pair factors and 2916 pair comparisons inserted. */
    static final class Builder {
        final int n,all,edges;
        final long[] incident,leaves,states,volume,peak,merged;
        final int[] boundary,order,heap,ma,mb,union,split;
        final boolean[] live;
        final long[] tie;
        int heapSize,pairs;
        static Builder complete(int n) {
            if(n<3 || n>MAX_N)throw new IllegalArgumentException("unsupported heap width");
            List<int[]> pairs=new ArrayList<>();
            for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)pairs.add(new int[]{i,j});
            return new Builder(n,pairs);
        }
        private Builder(int size,List<int[]> pairs) {
            n=size; all=(1<<n)-1; edges=pairs.size();
            int nodes=2*edges, cap=edges*edges+1;
            leaves=new long[nodes]; states=new long[nodes]; volume=new long[all+1];
            boundary=new int[nodes]; order=new int[nodes]; split=new int[nodes];
            live=new boolean[nodes]; incident=new long[n];
            peak=new long[cap]; merged=new long[cap]; tie=new long[cap];
            heap=new int[cap+1]; ma=new int[cap]; mb=new int[cap]; union=new int[cap];
            for(int i=0;i<edges;i++) {
                int[] edge=pairs.get(i);
                incident[edge[0]]|=1L<<i; incident[edge[1]]|=1L<<i;
                leaves[i]=1L<<i; boundary[i]=(1<<edge[0])|(1<<edge[1]);
            }
        }
        boolean better(int i,int j) {
            if(peak[i]!=peak[j])return peak[i]<peak[j];
            if(merged[i]!=merged[j])return merged[i]<merged[j];
            return tie[i]<tie[j];
        }
        void insert(int a,int b) {
            int i=pairs++, mask=0;
            long both=leaves[a]|leaves[b];
            for(int p=0;p<n;p++) {
                long inside=incident[p]&both;
                if(inside!=0 && inside!=incident[p]) mask|=1<<p;
            }
            ma[i]=a; mb[i]=b; union[i]=mask;
            merged[i]=volume[mask]; peak[i]=Math.max(merged[i],Math.max(states[a],states[b]));
            int width=Integer.bitCount(mask),count=Long.bitCount(both);
            int max=Math.max(width,Math.max(Integer.bitCount(boundary[a]),Integer.bitCount(boundary[b])));
            // The original nested scan visits active clusters by increasing serial.
            tie[i]=((((((long)max*16+width)*64+Math.abs(edges-2*count))*64+count)*256+a+b)*128+a)*128+b;
            int at=++heapSize;
            while(at>1 && better(i,heap[at/2])) { heap[at]=heap[at/2]; at/=2; }
            heap[at]=i;
        }
        int take() {
            while(heapSize>0) {
                int result=heap[1],v=heap[heapSize--],at=1;
                while(at*2<=heapSize) {
                    int c=at*2;
                    if(c<heapSize && better(heap[c+1],heap[c]))c++;
                    if(!better(heap[c],v))break;
                    heap[at]=heap[c]; at=c;
                }
                heap[at]=v;
                if(live[ma[result]] && live[mb[result]])return result;
            }
            throw new IllegalStateException("empty merge heap");
        }
        Integer build(int[] counts) {
            long product=1;
            for(int d:counts) {
                if(d<1 || d>65535 || product>(Long.MAX_VALUE/2)/d)return null;
                product*=d;
            }
            volume[0]=1;
            for(int i=1;i<=all;i++)volume[i]=volume[i&(i-1)]*counts[Integer.numberOfTrailingZeros(i)];
            pairs=heapSize=0;
            for(int b=0;b<edges;b++) {
                live[b]=true; states[b]=volume[boundary[b]];
                for(int a=0;a<b;a++)insert(a,b);
            }
            int center=-1,idx=0;
            for(int c=edges;c<2*edges-2;c++) {
                int i=take(),a=ma[i],b=mb[i];
                live[a]=live[b]=false; live[c]=true;
                order[a]=idx++; order[b]=idx++;
                leaves[c]=leaves[a]|leaves[b]; boundary[c]=union[i]; states[c]=merged[i];
                if((boundary[a]|boundary[b]|boundary[c])==all) {
                    if(center!=-1) return null; // degenerate central path
                    center=c; split[0]=a; split[1]=b; split[2]=c;
                }
                for(int j=0;j<c;j++) if(live[j])insert(j,c);
            }
            if(center<0)return null;
            for(int a=0;a<2*edges-2;a++)if(live[a])order[a]=idx;
            // All orientations visit the full clique once. Minimize the
            // final reduction width, preserving merge order on ties.
            int best = -1;
            for (int v : split) {
                int mask = boundary[v];
                if (mask == 0 || mask == all) return null;
                if (best < 0 || volume[mask] < volume[boundary[best]]
                        || volume[mask] == volume[boundary[best]] && order[v] < order[best]) best = v;
            }
            return boundary[best];
        }
    }
}
