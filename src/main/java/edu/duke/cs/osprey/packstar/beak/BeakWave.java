/* SPDX-License-Identifier: GPL-2.0-only */
package edu.duke.cs.osprey.packstar.beak;

import java.util.Arrays;
import static edu.duke.cs.osprey.packstar.beak.BeakCuda.*;

/** Host descriptors for the five kernels in beak.cu. */
final class BeakWave {
    final BeakCuda cuda;
    final int[] words=new int[META];
    final int[] counts=new int[5],grids=new int[5],starts=new int[5];
    int next,axis,maxColumns;
    BeakWave(BeakCuda cuda) { this.cuda=cuda; }
    void reset(int states) {
        if(states<1 || states>MAX_STATES)throw new IllegalArgumentException("wave width");
        next=0; axis=4*states*D; maxColumns=0;
        Arrays.fill(counts,0); Arrays.fill(grids,0); Arrays.fill(starts,0);
    }
    int descriptor(int type,int blocks) {
        if(counts[type]++==0)starts[type]=next;
        int t=D*next++;
        words[t]=grids[type]; grids[type]=Math.addExact(grids[type],blocks);
        return t;
    }
    void message(int s,int begin,int rows,int k,int nm,int nk,int mo,int ko,int ho) {
        if(rows==0)return;
        int t=k<=32?descriptor(1,(rows+7)/8):descriptor(2,rows);
        words[t+1]=rows; words[t+2]=k;
        words[t+3]=nm; words[t+4]=nk;
        words[t+5]=cuda.base[s]; words[t+6]=cuda.stride[s];
        words[t+7]=mo; words[t+8]=ko; words[t+9]=ho; words[t+10]=begin;
        maxColumns=Math.max(maxColumns,k);
    }
    int root(int i,int m,int mo,int ho,int readyRows,int readyH,int partial) {
        int tiles=(m+TILE-1)/TILE,t=descriptor(3,tiles);
        words[t+1]=m; words[t+2]=mo; words[t+3]=ho; words[t+4]=i;
        words[t+5]=tiles; words[t+6]=partial; words[t+7]=readyRows; words[t+8]=readyH;
        return partial+(tiles>1?tiles:0);
    }
    void collapse(int size,int partial) {
        if(partial>OUTPUT)throw new IllegalArgumentException("root tile capacity");
        if(partial>size) {
            starts[4]=starts[3]; grids[4]=counts[4]=size;
        }
    }
    void launch(BeakCuda.Queue queue) {
        queue.begin(words,axis);
        for(int i=0;i<5;i++) if(counts[i]!=0) {
            int limit=i==2?Math.max(1,268435456/maxColumns):Integer.MAX_VALUE;
            queue.launch(i,starts[i],counts[i],grids[i],limit);
        }
    }
}
