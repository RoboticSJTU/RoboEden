// Batch posed gripper spheres: eight independent configurations per AVX2 group.
#include <vamp/vector.hh>
#include <vamp/vector/math.hh>
#include <vamp/collision/environment.hh>
#include <vamp/collision/validity.hh>
#include <algorithm>
#include <array>
#include <memory>
#include <vector>
#include <cmath>
#include <limits>
#include <future>
#include <thread>
using V = vamp::FloatVector<8>;
using Environment = vamp::collision::Environment<V>;
extern "C" void *make_environment(const float *xyz, unsigned n, float rmin, float rmax, float padding) {
    try {
        auto env = std::make_unique<Environment>();
        // A union of small CAPTs preserves all points and bounds build cost.
        for (unsigned first = 0; first < n; first += 256) {
            std::vector<vamp::collision::Point> points;
            for (unsigned i = first; i < std::min(n, first + 256); ++i)
                points.push_back({xyz[3*i], xyz[3*i+1], xyz[3*i+2]});
            env->pointclouds.emplace_back(points, rmin, rmax, padding);
        }
        return env.release();
    } catch (...) { return nullptr; }
}
extern "C" void destroy_environment(void *env) { delete static_cast<Environment *>(env); }
extern "C" int check(void *handle, const float *sets, unsigned n, unsigned ns, unsigned char *valid) {
    try {
        const auto &env = *static_cast<Environment *>(handle);
        for (unsigned first = 0; first < n; first += 8) {
            V hit(0.F);
            for (unsigned sphere = 0; sphere < ns; ++sphere) {
                std::array<float,8> x, y, z, r;
                for (unsigned lane = 0; lane < 8; ++lane) {
                    const unsigned index = ((std::min(first+lane, n-1))*ns+sphere)*4;
                    x[lane]=sets[index]; y[lane]=sets[index+1]; z[lane]=sets[index+2]; r[lane]=sets[index+3];
                }
                hit = hit | vamp::sphere_environment_collision_mask(env,V(x),V(y),V(z),V(r));
                if (hit.all()) break;
            }
            const auto mask = hit.to_array();
            for (unsigned lane = 0; lane < std::min(8U,n-first); ++lane)
                valid[first+lane] = mask[lane] == 0.F;
        }
        return 0;
    } catch (...) { return -1; }
}

// Transform open gripper spheres directly in SIMD query lanes: no (B,S,4)
// temporary or separate Python point transforms.
extern "C" int check_poses(void *handle, const float *poses, unsigned n,
                           const float *spheres, unsigned ns, unsigned char *valid) {
    try {
        const auto &env=*static_cast<Environment *>(handle);
        auto solve = [&](unsigned begin, unsigned end) {
          for (unsigned first=begin;first<end;first+=8) {
            std::array<V,12> T;
            for (unsigned k=0;k<12;++k) {
                std::array<float,8> row;
                for (unsigned lane=0;lane<8;++lane)
                    row[lane]=poses[16*std::min(first+lane,end-1)+k];
                T[k]=V(row);
            }
            V hit(0.F);
            for (unsigned s=0;s<ns;++s) {
                const float *p=spheres+4*s;
                const V x=T[0]*p[0]+T[1]*p[1]+T[2]*p[2]+T[3];
                const V y=T[4]*p[0]+T[5]*p[1]+T[6]*p[2]+T[7];
                const V z=T[8]*p[0]+T[9]*p[1]+T[10]*p[2]+T[11];
                hit=hit | vamp::sphere_environment_collision_mask(env,x,y,z,V(p[3]));
                if (hit.all()) break;
            }
            const auto mask=hit.to_array();
            for (unsigned lane=0;lane<std::min(8U,end-first);++lane)
                valid[first+lane]=mask[lane]==0.F;
          }
        };
        if (n>=128 && std::thread::hardware_concurrency()>1) {
            const unsigned middle=((n+15)/16)*8;
            auto first=std::async(std::launch::async,solve,0,middle);
            solve(middle,n);first.get();
        } else solve(0,n);
        return 0;
    } catch (...) { return -1; }
}

// U outline from explicit robot config: two Z fingers, one X rear bridge.
// The point-ball/axis-aligned-line intersection is analytic, including endpoints.
// No source mesh, FK, or collision-sphere dimensions enter this bound.
extern "C" int segment_depth(const float *poses, unsigned n, const float *segments,
                             const float *points, unsigned np, float padding, float *depths) {
    try {
        for (unsigned b=0;b<n;++b) {
            const float *T=poses+16*b;
            double limit=INFINITY;
            for (unsigned j=0;j<np;++j) {
                const double dx=double(points[3*j])-T[3], dy=double(points[3*j+1])-T[7], dz=double(points[3*j+2])-T[11];
                const double x=dx*T[0]+dy*T[4]+dz*T[8], y=dx*T[1]+dy*T[5]+dz*T[9];
                const double z=dx*T[2]+dy*T[6]+dz*T[10];
                for (unsigned s=0;s<3;++s) {
                    const float *a=segments+6*s, *c=a+3;
                    const double rx=std::max({double(std::min(a[0],c[0]))-x, 0., x-std::max(a[0],c[0])});
                    const double ry=std::max({double(std::min(a[1],c[1]))-y, 0., y-std::max(a[1],c[1])});
                    const double remaining=double(padding)*padding-rx*rx-ry*ry;
                    if (remaining>=0)
                        limit=std::min(limit,z-std::max(a[2],c[2])-std::sqrt(remaining));
                }
            }
            depths[b]=float(limit);
        }
        return 0;
    } catch (...) { return -1; }
}

// First entry into the union of point/sphere collision intervals along root +Z.
// A root-local XY grid prunes pairs without sampling or approximating geometry.
static int insertion_depth_impl(const float *poses, unsigned n, const float *spheres,
                               unsigned ns, const float *points, unsigned np,
                               float padding, float *depths,
                               const float *segments=nullptr, float *geometry_depths=nullptr) {
    try {
        const double cell = .004;
        double xmin=INFINITY, xmax=-INFINITY, ymin=INFINITY, ymax=-INFINITY;
        for (unsigned s=0;s<ns;++s) {
            const float *b=spheres+4*s; const double r=double(b[3])+padding;
            xmin=std::min(xmin,double(b[0])-r); xmax=std::max(xmax,double(b[0])+r);
            ymin=std::min(ymin,double(b[1])-r); ymax=std::max(ymax,double(b[1])+r);
        }
        const int nx=int(std::ceil((xmax-xmin)/cell))+1, ny=int(std::ceil((ymax-ymin)/cell))+1;
        if (nx<=0 || ny<=0 || double(nx)*ny>1000000) return -1;
        auto solve = [&](unsigned begin, unsigned end) {
          std::vector<int> head(nx*ny), next(np);
          std::vector<std::array<double,3>> local(np);
          for (unsigned b=begin;b<end;++b) {
            std::fill(head.begin(),head.end(),-1);
            const float *T=poses+16*b;
            double geometry_limit=INFINITY;
            for (unsigned j=0;j<np;++j) {
                const double dx=double(points[3*j])-T[3], dy=double(points[3*j+1])-T[7], dz=double(points[3*j+2])-T[11];
                const double x=dx*T[0]+dy*T[4]+dz*T[8], y=dx*T[1]+dy*T[5]+dz*T[9];
                // Geometry first, reusing the same local-point transform as
                // the sphere acceleration structure. U lines share sweep Y.
                if (segments && std::abs(y-segments[1])<=padding) {
                    const double z=dx*T[2]+dy*T[6]+dz*T[10];
                    for (unsigned s=0;s<3;++s) {
                        const float *a=segments+6*s, *c=a+3;
                        const double rx=std::max({double(std::min(a[0],c[0]))-x,0.,x-std::max(a[0],c[0])});
                        const double ry=y-a[1];
                        const double remaining=double(padding)*padding-rx*rx-ry*ry;
                        if (remaining>=0) geometry_limit=std::min(geometry_limit,
                            z-std::max(a[2],c[2])-std::sqrt(remaining));
                    }
                }
                if (x<xmin || x>xmax || y<ymin || y>ymax) continue;
                local[j]={x,y,dx*T[2]+dy*T[6]+dz*T[10]};
                const int k=int((x-xmin)/cell)*ny+int((y-ymin)/cell);
                next[j]=head[k];head[k]=int(j);
            }
            if (geometry_depths) geometry_depths[b]=float(geometry_limit);
            double limit=INFINITY;
            for (unsigned s=0;s<ns;++s) {
                const float *ball=spheres+4*s; const double r=double(ball[3])+padding;
                const int x0=std::max(0,int((ball[0]-r-xmin)/cell)), x1=std::min(nx-1,int((ball[0]+r-xmin)/cell));
                const int y0=std::max(0,int((ball[1]-r-ymin)/cell)), y1=std::min(ny-1,int((ball[1]+r-ymin)/cell));
                for (int x=x0;x<=x1;++x) for (int y=y0;y<=y1;++y)
                    for (int j=head[x*ny+y];j>=0;j=next[j]) {
                        const double dx=local[j][0]-ball[0],dy=local[j][1]-ball[1];
                        const double remaining=r*r-dx*dx-dy*dy;
                        if (remaining>=0) limit=std::min(limit,local[j][2]-ball[2]-std::sqrt(remaining));
                    }
            }
            depths[b]=float(limit);
          }
        };
        // Bounded two-worker batch, independent of BLAS/OpenMP global settings.
        if (n>=128 && std::thread::hardware_concurrency()>1) {
            auto first=std::async(std::launch::async,solve,0,n/2);
            solve(n/2,n);first.get();
        } else solve(0,n);
        return 0;
    } catch (...) { return -1; }
}

extern "C" int insertion_depth(const float *poses, unsigned n, const float *spheres,
                               unsigned ns, const float *points, unsigned np,
                               float padding, float *depths) {
    return insertion_depth_impl(poses,n,spheres,ns,points,np,padding,depths);
}

extern "C" int bounded_insertion_depth(const float *poses, unsigned n, const float *segments,
                                       const float *spheres, unsigned ns, const float *points,
                                       unsigned np, float padding, float *geometry_depths, float *depths) {
    return insertion_depth_impl(poses,n,spheres,ns,points,np,padding,depths,segments,geometry_depths);
}
