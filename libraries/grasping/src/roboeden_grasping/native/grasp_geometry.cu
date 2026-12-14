// Independent, bounded scratch per call. All arrays belong to the calling torch stream.
#include <cuda_runtime.h>
#include <math_constants.h>

namespace {
__device__ inline double project(double x, double y, double z, const float *t) {
    return fma(z, double(t[8]), fma(x, double(t[0]), y * double(t[4])));
}

__device__ inline float warp_min(float a) {
    for (int offset = 16; offset; offset >>= 1)
        a = fminf(a, __shfl_down_sync(0xffffffff, a, offset));
    return a;
}

// Invert the native XY lookup. Index the fixed gripper once, then stream each
// observed point through the gripper frame. Both limits still use FP64.
__global__ void sweep(const float *poses, const float *segments, const float4 *balls,
                      const float3 *cloud, int n, double pad, const int *offset,
                      const int *ids, double xmin, double ymin, int nx, int ny, float2 *out) {
    const int tid = threadIdx.x;
    const float *t = poses + blockIdx.x * 16;
    double outline = CUDART_INF, sphere = CUDART_INF;
    for (int i = tid; i < n; i += blockDim.x) {
        float3 p = cloud[i];
        double dx = double(p.x) - t[3], dy = double(p.y) - t[7], dz = double(p.z) - t[11];
        double y = project(dx, dy, dz, t + 1);
        int iy = __double2int_rd((y - ymin) * 250.);
        bool line = fabs(y - segments[1]) <= pad;
        if (!line && unsigned(iy) >= unsigned(ny)) continue;
        double x = project(dx, dy, dz, t);
        int ix = __double2int_rd((x - xmin) * 250.);
        if (!line && unsigned(ix) >= unsigned(nx)) continue;
        double z = project(dx, dy, dz, t + 2);
        if (line) {
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                const float *a = segments + 6*j;
                double rx = fmax(0., fmax(fminf(a[0],a[3])-x, x-fmaxf(a[0],a[3])));
                double ry = y - a[1];
                double residual = fma(-ry,ry,fma(-rx,rx,pad*pad));
                if (residual >= 0.)
                    outline = fmin(outline, z - fmaxf(a[2],a[5]) - sqrt(residual));
            }
        }
        if (unsigned(ix) >= unsigned(nx) || unsigned(iy) >= unsigned(ny)) continue;
        int cell = ix*ny + iy;
        for (int j = offset[cell]; j < offset[cell+1]; ++j) {
            float4 b = balls[ids[j]];
            double u = x-b.x, v = y-b.y, r = double(b.w)+pad;
            double residual = fma(-v,v,fma(-u,u,r*r));
            if (residual >= 0.) sphere = fmin(sphere, z - b.z - sqrt(residual));
        }
    }
    __shared__ float2 minima[8];
    float a = warp_min(float(outline)), b = warp_min(float(sphere));
    if (!(tid & 31)) minima[tid >> 5] = make_float2(a,b);
    __syncthreads();
    if (!tid) {
        for (int i = 1; i < 8; ++i) {
            a = fminf(a, minima[i].x);
            b = fminf(b, minima[i].y);
        }
        out[blockIdx.x] = make_float2(a,b);
    }
}

// Hash cells are 1/64 m. Aliases only add candidates; every hit must pass
// the same distance test and the original chunk's XY inclusion bounds.
__device__ inline int bin(int x, int y) { return ((x & 511) << 9) | (y & 511); }
__global__ void index_points(const float3 *points, int n, int *heads, int *next) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    float3 p = points[j];
    int slot = bin(__float2int_rd(p.x*64), __float2int_rd(p.y*64));
    next[j] = atomicExch(heads + slot, j);
}

__global__ void lift(const float3 *centers, const float *radius, int ns,
                     const float3 *points, const int *heads, const int *next,
                     const float4 *bounds, int chunk, int steps, float limit,
                     float eps, float2 *result) {
    int row = blockIdx.x, tid = threadIdx.x;
    float4 slab = bounds[row / chunk];
    __shared__ float ends[128];
    float shift = 0.f;
    for (int step = 0; step <= steps; ++step) {
        float end = -1.f;
        for (int s = tid; s < ns; s += blockDim.x) {
            float3 c = centers[row * ns + s];
            float r = radius[s];
            // Include one neighboring bin on each side for rounded tangencies.
            int x0 = __float2int_rd((c.x-r)*64)-1, x1 = __float2int_rd((c.x+r)*64)+1;
            int y0 = __float2int_rd((c.y-r)*64)-1, y1 = __float2int_rd((c.y+r)*64)+1;
            for (int x=x0; x<=x1; ++x) for (int y=y0; y<=y1; ++y)
                for (int j=heads[bin(x,y)]; j>=0; j=next[j]) {
                    float3 p = points[j];
                    if (p.x < slab.x || p.y < slab.y || p.x > slab.z || p.y > slab.w) continue;
                    float u = c.x-p.x, v = c.y-p.y;
                    float residual = r*r - (u*u + v*v);
                    if (residual < 0) continue;
                    float h = p.z-c.z, half_width = sqrtf(residual);
                    if (h-half_width <= shift && h+half_width >= shift)
                        end = fmaxf(end,h+half_width+eps);
                }
        }
        ends[tid] = end;
        __syncthreads();
        for (int stride=64; stride; stride >>= 1) {
            if (tid < stride) ends[tid] = fmaxf(ends[tid],ends[tid+stride]);
            __syncthreads();
        }
        float dest = ends[0];
        __syncthreads();
        if (step == steps || dest <= shift || dest > limit) {
            bool ok = step == steps ? dest < 0 : dest <= shift;
            if (!tid) result[row] = make_float2(step < steps && dest > limit ? limit : shift, ok);
            return;
        }
        shift = dest;
    }
}
}

extern "C" int depth_batch(cudaStream_t stream, int batch, const float *poses,
    const float *segments, const float4 *balls, const float3 *points, int count,
    float pad, const int *offsets, const int *ids, double xmin, double ymin,
    int nx, int ny, float2 *out) {
    sweep<<<batch,256,0,stream>>>(poses,segments,balls,points,count,pad,offsets,ids,xmin,ymin,nx,ny,out);
    return int(cudaGetLastError());
}

extern "C" int lift_batch(cudaStream_t stream, int batch, const float3 *centers,
    const float *radii, int ns, const float3 *points, int n, int *heads, int *next,
    const float4 *bounds, int chunk, int steps, float limit, float eps, float2 *out) {
    index_points<<<(n+255)/256,256,0,stream>>>(points,n,heads,next);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return int(err);
    lift<<<batch,128,0,stream>>>(centers,radii,ns,points,heads,next,bounds,chunk,steps,limit,eps,out);
    return int(cudaGetLastError());
}
