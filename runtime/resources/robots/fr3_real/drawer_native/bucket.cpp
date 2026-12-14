#include <memory>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <vamp/collision/environment.hh>
namespace nb = nanobind;
namespace vc = vamp::collision;
using Cloud = nb::ndarray<nb::numpy, const float, nb::shape<-1,3>, nb::c_contig, nb::device::cpu>;
using vc::Point;
using vc::Volume;
using vc::CAPT;

struct Builder {
    CAPT &tree;
    std::vector<Point> points;
    std::vector<unsigned> order;
    unsigned leaf_count;
    float max_distance;
    static Volume empty_box() {
        return {{INFINITY,INFINITY,INFINITY},{-INFINITY,-INFINITY,-INFINITY}};
    }
    void split(unsigned node, unsigned depth, size_t first, size_t last, const Volume& cell,
               const std::vector<unsigned>& candidates) {
        if (node >= leaf_count-1) {
            constexpr size_t width = CAPT::FVectorT::num_scalars;
            std::array<std::array<float,width>,3> coords;
            Volume box = empty_box();
            size_t lane = 0;
            auto flush = [&]() {
                for (unsigned axis=0; axis<3; ++axis) {
                    std::fill(coords[axis].begin()+lane,coords[axis].end(),INFINITY);
                    tree.affordances[axis].emplace_back(coords[axis]);
                }
                lane = 0;
            };
            for (auto id:candidates) {
                const auto& p=points[id];
                if (cell.distsq_to(p)>max_distance*max_distance) continue;
                box.extend(p);
                for (unsigned axis=0; axis<3; ++axis) coords[axis][lane]=p[axis];
                if (++lane==width) flush();
            }
            if (lane) flush();
            tree.aabbs.push_back(box);
            tree.aff_starts.push_back(tree.affordances[0].size());
            return;
        }
        unsigned axis = depth%3;
        size_t middle = first + (last-first)/2;
        std::nth_element(order.begin()+first, order.begin()+middle, order.begin()+last,
                         [&](unsigned a,unsigned b){return points[a][axis]<points[b][axis];});
        float plane = points[order[middle]][axis];
        tree.tests[node] = plane;
        auto lo=cell,hi=cell;
        lo.upper[axis]=hi.lower[axis]=plane;
        std::vector<unsigned> left,right;
        for (auto id:candidates) {
            if (points[id][axis]<=plane+max_distance) left.push_back(id);
            if (points[id][axis]>=plane-max_distance) right.push_back(id);
        }
        split(2*node+1, depth+1, first,middle,lo,left);
        split(2*node+2, depth+1, middle,last,hi,right);
    }
};
static void append(vc::Environment<float>& env, Cloud data,float rmin,float rmax,float rp,unsigned width) {
    if (data.shape(0)<2 || width<2) throw std::invalid_argument("Expected at least two points and positive leaf capacity");
    // Initialize the existing CAPT layout and populate its immutable buffers.
    env.pointclouds.emplace_back(std::vector<Point>{{0,0,0}},rmin,rmax,rp);
    auto &t=env.pointclouds.back();
    unsigned leaves=1; t.nlog2=0;
    while (leaves*width<data.shape(0)) {leaves*=2; ++t.nlog2;}
    t.tests.resize(leaves-1);t.aff_starts.assign(1,0);t.aabbs.clear();
    for (auto& v:t.affordances) v.clear();
    t.aabb_top=Builder::empty_box();
    // A conservative broad-phase tolerance for meter-scale replay coordinates.
    Builder b{t,{}, {}, leaves,rmax+rp+1.e-6f};
    for (size_t i=0;i<data.shape(0);++i) {
        Point p{data(i,0),data(i,1),data(i,2)};
        b.points.push_back(p); b.order.push_back(i); t.aabb_top.extend(p);
    }
    auto candidates=b.order;
    b.split(0,0,0,b.order.size(),{{-INFINITY,-INFINITY,-INFINITY},{INFINITY,INFINITY,INFINITY}},candidates);
    if (!t.is_valid()) throw std::runtime_error("Invalid CAPT buffers");
}
void bind_bucket(nb::module_ &m) {m.def("append",&append);}
