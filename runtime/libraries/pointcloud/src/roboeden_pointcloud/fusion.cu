// Fused double-precision unprojection and exact grid-key reduction.
#include <cuda_runtime.h>
#include <stdint.h>
using Key=unsigned long long;
struct Calibration {double k[9],t[12],origin[3],cell,offset;};
__device__ double dot(const double *r,double x,double y,double z){
    return fma(r[2],z,fma(r[1],y,r[0]*x));
}
__global__ void fuse(const float* z,const unsigned char* rgb,int width,int n,Calibration c,
                     Key* keys,int* values,int cap,int* error){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    double d=z[i];
    if(!(d>0 && isfinite(d)))return;
    if(d>8.){atomicExch(error,1);return;}
    double u=i%width+c.offset,v=i/width+c.offset;
    double scale=d/dot(c.k+6,u,v,1.);
    double x=dot(c.k,u,v,1.)*scale,y=dot(c.k+3,u,v,1.)*scale,w=dot(c.k+6,u,v,1.)*scale;
    Key key=0;
    for(int a=0;a<3;a++){
        double s=(dot(c.t+4*a,x,y,w)+c.t[4*a+3]-c.origin[a])/c.cell;
        if(!(s>=-524288 && s<524288)){atomicExch(error,1);return;}
        // Recompute the full frame with the reference implementation if
        // rounding of the backprojection could change a voxel assignment.
        double ray_bound=d*(1.+fabs(c.k[0]*u)+fabs(c.k[2])+fabs(c.k[4]*v)+fabs(c.k[5]));
        double tolerance=32.*0x1p-52*((ray_bound+fabs(c.t[4*a+3])+fabs(c.origin[a]))/c.cell+fabs(s)+1.);
        if(fabs(s-nearbyint(s))<tolerance){atomicExch(error,1);return;}
        key=(key<<20) | (int(floor(s))+524288);
    }
    Key h=key;
    h^=h>>30; h*=0xbf58476d1ce4e5b9ULL; h^=h>>27; h*=0x94d049bb133111ebULL; h^=h>>31;
    int k=int(h)&(cap-1);
    for(int j=0;j<128;j++,k=(k+1)&(cap-1)){
        Key prior=atomicCAS(keys+k,~0ULL,key);
        if(prior==~0ULL || prior==key){
            for(int a=0;a<3;a++)atomicAdd(values+4*k+a,int(rgb[3*i+a]));
            atomicAdd(values+4*k+3,1);
            return;
        }
    }
    atomicExch(error,1);
}
extern "C" int project(const float* d,const unsigned char* rgb,int width,int n,const Calibration* c,
                       Key* keys,int* values,int cap,int* error,cudaStream_t stream){
    fuse<<<(n+255)/256,256,0,stream>>>(d,rgb,width,n,*c,keys,values,cap,error);
    return int(cudaGetLastError());
}
