// SPDX-License-Identifier: GPL-2.0-only
// Same integer layout for both modules. The scalar type must match the
// factor, message and result buffers owned by BeakCuda.
#ifdef BEAK_FP32
#include <math.h>
using Real = float;
__device__ inline Real unaryValue(const int* a) { return __int_as_float(a[1]); }
__device__ inline Real beakExp(Real x) { return expf(x); }
__device__ inline Real beakLog(Real x) { return logf(x); }
__device__ void lse_update(float *m, float *s, float x) {
	if (isnan(x)) { *m = NAN; *s = NAN; return; }
	if (x == -INFINITY) return;
	if (isnan(*m)) return;
	if (x > *m) {
		*s = (*m == -INFINITY) ? 1.0f : (*s) * expf(*m - x) + 1.0f;
		*m = x;
	} else {
		*s += expf(x - *m);
	}
}
__device__ float max_nan(float a, float b) {
	if (isnan(a) || isnan(b)) { return NAN; }
	return fmaxf(a, b);
}
#else
#include "dp.cu"
using Real = double;
__device__ inline Real unaryValue(const int* a) { return __hiloint2double(a[2],a[1]); }
__device__ inline Real beakExp(Real x) { return exp(x); }
__device__ inline Real beakLog(Real x) { return log(x); }
#endif

// The arena is addressed in slots. Each tile has a Real energy column
// followed by one packed unsigned-short column per axis.
struct alignas(8) Assignment { unsigned char data[32]; };
constexpr int DESC=32, CTA=256, ROOT_TILE=4096;

// Prefixes identify ready tasks without a row-sized block-to-task map.
__device__ __forceinline__ const int* descriptor(const int* meta,int start,int n,int& block) {
    const int* first=meta+DESC*start;
    int lo=0,hi=n;
    while(lo+1<hi) {
        int m=(lo+hi)/2;
        if(first[m*DESC]<=block)lo=m; else hi=m;
    }
    const int *t=first+lo*DESC;
    block-=t[0];
    return t;
}

// Each arena offset is in 32-byte slots. Energies are followed by one
// contiguous RC column per active axis. Digit offsets come from a wide
// mixed-radix block origin on the host, never a truncated global row id.
__device__ __forceinline__ const unsigned short* ids(const Assignment* e,int off,int rows) {
    return reinterpret_cast<const unsigned short*>(reinterpret_cast<const Real*>(e+off)+rows);
}
extern "C" __global__ void beak_energy(const int* meta,int start,int n,int offset,
        const Real *f,Assignment *e) {
    int b=blockIdx.x+offset;
    const int* t=descriptor(meta,start,n,b);
    int row=b*CTA+threadIdx.x, rows=t[2];
    if(row>=rows)return;
    Real* energy=reinterpret_cast<Real*>(e+t[1]);
    unsigned short* rc=reinterpret_cast<unsigned short*>(energy+rows);
    int rem=row;
    Real value=0;
    f+=t[4];
    for(int i=t[3]-1;i>=0;i--) {
        const int* axis=meta+t[6]+3*i;
        rem+=axis[1];
        const int* a=meta+axis[2]+3*(rem%axis[0]);
        rem/=axis[0];
        value+=unaryValue(a);
        for(int j=i+1;j<t[3];j++)value+=f[a[0]*t[5]+rc[j*rows+row]];
        rc[i*rows+row]=a[0];
    }
    energy[row]=value;
}

__device__ __forceinline__ Real warp_max(Real x) {
    for(int d=16;d;d>>=1) x=max_nan(x,__shfl_down_sync(0xffffffffu,x,d));
    return __shfl_sync(0xffffffffu,x,0);
}

__device__ __forceinline__ Real warp_sum(Real x) {
    for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffffu,x,d);
    return x;
}

template<int Lanes>
__device__ __forceinline__ Real reduce_lse(Real mx,Real sum) {
    // Same max/rescale/add scheme as full_dp_n_children. Preserve the 256
    // lane reduction order on larger rows. Use one warp for short rows.
    if constexpr (Lanes==32) {
        Real top=warp_max(mx);
        Real total=warp_sum(top==-INFINITY?Real(0):sum*beakExp(mx-top));
        return top==-INFINITY || isnan(top)?top:top+beakLog(total);
    } else {
        __shared__ Real s[2*CTA];
        int i=threadIdx.x;
        s[i]=mx; __syncthreads();
        for(int d=CTA/2;d;d>>=1) {
            if(i<d)s[i]=max_nan(s[i],s[i+d]);
            __syncthreads();
        }
        Real top=s[0];
        s[CTA+i]=top==-INFINITY?Real(0):sum*beakExp(mx-top);
        __syncthreads();
        for(int d=CTA/2;d;d>>=1) {
            if(i<d)s[CTA+i]+=s[CTA+i+d];
            __syncthreads();
        }
        return top==-INFINITY || isnan(top)?top:top+beakLog(s[CTA]);
    }
}

template<int Lanes,int M,int K>
__device__ __forceinline__ Real contract_row(const int* t,int row,int lane,
        const Real* f,const Assignment* e,Real invRT) {
    const unsigned short* left=ids(e,t[7],t[1])+row;
    const unsigned short* right=ids(e,t[8],t[2]);
    const Real* rightE=reinterpret_cast<const Real*>(e+t[8]);
    int stride=t[6];
    f+=t[5];
    int nm=M?M:t[3],nk=K?K:t[4];
    Real mx=-INFINITY,sum=0;
    for(int col=lane;col<t[2];col+=Lanes) {
        Real value=rightE[col];
        for(int i=0;i<nk;i++) {
            int off=(int)right[i*t[2]+col]*stride;
            for(int j=0;j<nm;j++)value+=f[off+left[j*t[1]]];
        }
        lse_update(&mx,&sum,-value*invRT);
    }
    return reduce_lse<Lanes>(mx,sum);
}
template<int Lanes>
__device__ __forceinline__ void message(const int* meta,int start,int n,int offset,
        const Real *f,const Assignment *e,Real *h,Real invRT) {
    int b=blockIdx.x+offset;
    const int* t=descriptor(meta,start,n,b);
    int row=b*(CTA/Lanes)+threadIdx.x/Lanes,lane=threadIdx.x%Lanes;
    if(row>=t[1])return;
    row+=t[10];
    Real y;
    if(t[3]==5 && t[4]==1)y=contract_row<Lanes,5,1>(t,row,lane,f,e,invRT);
    else if(t[3]==6 && t[4]==2)y=contract_row<Lanes,6,2>(t,row,lane,f,e,invRT);
    else if(t[3]==7 && t[4]==4)y=contract_row<Lanes,7,4>(t,row,lane,f,e,invRT);
    else if(t[3]==6 && t[4]==5)y=contract_row<Lanes,6,5>(t,row,lane,f,e,invRT);
    else if(t[3]==5 && t[4]==2)y=contract_row<Lanes,5,2>(t,row,lane,f,e,invRT);
    else y=contract_row<Lanes,0,0>(t,row,lane,f,e,invRT);
    if(!lane)h[t[9]+row]=y;
}
extern "C" __global__ void beak_warp(const int* meta,int start,int n,int offset,
        const Real* f,const Assignment* e,Real* h,Real invRT) {
    message<32>(meta,start,n,offset,f,e,h,invRT);
}
extern "C" __global__ void beak_block(const int* meta,int start,int n,int offset,
        const Real* f,const Assignment* e,Real* h,Real invRT) {
    message<CTA>(meta,start,n,offset,f,e,h,invRT);
}

// Large one-row root reductions use independent tiles instead of one long-lived CTA.
extern "C" __global__ void beak_root(const int* meta,int start,int n,int offset,
        const Assignment* e,const Real* h,Real* z,Real invRT) {
    int b=blockIdx.x+offset;
    const int* t=descriptor(meta,start,n,b);
    int from=b*ROOT_TILE, end=min(t[1],from+ROOT_TILE);
    Real mx=-INFINITY,sum=0;
    for(int i=from+threadIdx.x;i<end;i+=CTA) {
        Real y=h[t[3]+i]-reinterpret_cast<const Real*>(e+t[2])[i]*invRT;
        lse_update(&mx,&sum,y);
    }
    Real result=reduce_lse<CTA>(mx,sum);
    if(threadIdx.x==0)z[t[5]==1?t[4]:t[6]+b]=result;
}
extern "C" __global__ void beak_collapse(const int* meta,int start,int n,int offset,Real* z) {
    int b=blockIdx.x+offset;
    const int* t=meta+(start+b)*DESC;
    if(t[5]==1)return;
    Real mx=-INFINITY,sum=0;
    for(int k=threadIdx.x;k<t[5];k+=CTA)lse_update(&mx,&sum,z[t[6]+k]);
    Real result=reduce_lse<CTA>(mx,sum);
    if(threadIdx.x==0)z[t[4]]=result;
}
