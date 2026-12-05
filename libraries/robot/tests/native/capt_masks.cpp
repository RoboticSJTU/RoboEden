// Independent native regression: query lanes against upstream scalar CAPT and
// exhaustive point-distance geometry. No generated robot masks are involved.
#include <vamp/collision/capt.hh>
#include <cmath>
#include <iostream>
#include <random>

int main() {
    using namespace vamp;
    using namespace vamp::collision;
    std::mt19937 rng(4281);
    std::uniform_real_distribution<float> point(-1.F, 1.F), radius(.001F, .2F);
    std::size_t checked = 0;
    for (const auto count : {1, 7, 8, 9, 129, 1024}) {
        std::vector<Point> cloud;
        for (int i=0; i<count; ++i) cloud.push_back({point(rng),point(rng),point(rng)});
        CAPT tree(cloud,.001F,.2F,.002F);
        for (int batch=0; batch<256; ++batch) {
            std::array<std::array<float,FloatVectorWidth>,3> xyz;
            std::array<float,FloatVectorWidth> radii;
            for (std::size_t lane=0; lane<FloatVectorWidth; ++lane) {
                radii[lane]=radius(rng);
                for (std::size_t axis=0; axis<3; ++axis)
                    xyz[axis][lane]=lane%3==0 ? cloud[(batch+lane)%count][axis] : point(rng)*1.3F;
            }
            const auto flags=tree.collides_simd_mask(
                {FloatVector<>(xyz[0]),FloatVector<>(xyz[1]),FloatVector<>(xyz[2])},
                FloatVector<>(radii)).to_array();
            for (std::size_t lane=0; lane<FloatVectorWidth; ++lane) {
                Point q{xyz[0][lane],xyz[1][lane],xyz[2][lane]};
                bool brute=false;
                for (const auto &p:cloud) {
                    auto dx=p[0]-q[0],dy=p[1]-q[1],dz=p[2]-q[2];
                    auto r=radii[lane]+.002F;
                    brute=brute || dx*dx+dy*dy+dz*dz<=r*r;
                }
                if ((flags[lane]!=0.F)!=tree.collides(q,radii[lane]) || (flags[lane]!=0.F)!=brute) {
                    std::cerr<<"Mask mismatch count="<<count<<" batch="<<batch<<" lane="<<lane<<'\n';
                    return 1;
                }
                ++checked;
            }
        }
    }
    std::cout<<checked<<" independent lane queries passed\n";
}
