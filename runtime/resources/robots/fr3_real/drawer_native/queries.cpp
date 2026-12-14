#include <memory>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>
#include <vamp/vector.hh>
#include "nanoflann.hpp"
namespace nb=nanobind;
using Cloud=nb::ndarray<nb::numpy,const float,nb::shape<-1,3>,nb::c_contig,nb::device::cpu>;
using Balls=nb::ndarray<nb::numpy,const float,nb::shape<-1,-1,4>,nb::c_contig,nb::device::cpu>;
using States=nb::ndarray<nb::numpy,const float,nb::shape<-1,9>,nb::c_contig,nb::device::cpu>;
struct Index {
    std::vector<std::array<float,3>> points;
    size_t kdtree_get_point_count() const {return points.size();}
    float kdtree_get_pt(size_t i,size_t dim) const {return points[i][dim];}
    template<class Box> bool kdtree_get_bbox(Box&) const {return false;}
    using Tree=nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<float,Index>,Index,3>;
    std::unique_ptr<Tree> tree;
    explicit Index(Cloud cloud) {
        for(size_t i=0;i<cloud.shape(0);++i) points.push_back({cloud(i,0),cloud(i,1),cloud(i,2)});
        tree=std::make_unique<Tree>(3,*this,nanoflann::KDTreeSingleIndexAdaptorParams(10));
    }
    struct AnyHit {
        using DistanceType=float;
        float limit;
        bool hit=false;
        size_t size() const {return hit;}
        bool full() const {return hit;}
        void sort() const {}
        float worstDist() const {return std::nextafter(limit,INFINITY);}
        bool addPoint(float distance,size_t) {hit=distance<=limit; return !hit;}
    };
    std::vector<bool> valid(Balls balls,float radius) const {
        std::vector<bool> result(balls.shape(0),true);
        for(size_t i=0;i<result.size();++i) for(size_t j=0;j<balls.shape(1);++j) {
            float r=balls(i,j,3)+radius;
            AnyHit test{r*r};
            tree->findNeighbors(test,&balls(i,j,0));
            if(test.hit) {result[i]=false;break;}
        }
        return result;
    }
};
// Match float32 vector arithmetic in CollisionContext::validate_motions.
static nb::tuple samples(States starts,States ends) {
    if(starts.shape(0)!=ends.shape(0)) throw std::invalid_argument("Endpoint shape mismatch");
    using Q=vamp::FloatVector<9>;
    auto output=std::make_unique<std::vector<float>>();
    std::vector<size_t> offsets{0};
    for(size_t i=0;i<starts.shape(0);++i) {
        std::array<float,9> a,b;
        for(size_t j=0;j<9;++j){a[j]=starts(i,j);b[j]=ends(i,j);}
        auto delta=Q(b)-Q(a);
        size_t blocks=std::max(1.f,std::ceil(delta.l2_norm()/8.f*32.f));
        auto back=delta/(8*blocks);
        std::array<vamp::FloatVector<8>,9> lanes;
        const vamp::FloatVector<8> percents(std::array<float,8>{.125f,.25f,.375f,.5f,.625f,.75f,.875f,1.f});
        for(size_t j=0;j<9;++j) lanes[j]=Q(a).broadcast(j)+delta.broadcast(j)*percents;
        for(size_t k=0;k<blocks;++k) {
            for(size_t lane=0;lane<8;++lane) for(size_t j=0;j<9;++j) output->push_back(lanes[j].to_array()[lane]);
            for(size_t j=0;j<9;++j) lanes[j]=lanes[j]-back.broadcast(j);
        }
        offsets.push_back(output->size()/9);
    }
    auto raw=output.release();
    nb::capsule owner(raw,[](void* p) noexcept {delete static_cast<std::vector<float>*>(p);});
    nb::ndarray<nb::numpy,float> array(raw->data(),{raw->size()/9,9},owner);
    return nb::make_tuple(array,offsets);
}
void bind_queries(nb::module_ &m) {
    nb::class_<Index>(m,"Index").def(nb::init<Cloud>()).def("valid",&Index::valid);
    m.def("samples",&samples);
}
