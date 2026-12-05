// Point-level batch updates: independent geometry oracle and full CAPT rebuilds.
#include <vamp/collision/capt.hh>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace vamp;
using namespace vamp::collision;

void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

std::size_t checked = 0;
void compare(const CAPT &tree, const std::vector<Point> &points,
             const std::vector<unsigned char> &active, std::mt19937 &rng) {
    std::vector<Point> cloud;
    for (std::size_t i=0; i<points.size(); ++i) if (active[i]) cloud.push_back(points[i]);
    CAPT rebuilt(cloud, tree.r_min, tree.r_max, tree.r_point);
    std::uniform_real_distribution<float> coord(-2.F, 2.F), radius(tree.r_min, tree.r_max);
    for (int batch=0; batch<96; ++batch) {
        std::array<std::array<float, FloatVectorWidth>, 3> xyz;
        std::array<float, FloatVectorWidth> radii;
        for (std::size_t lane=0; lane<FloatVectorWidth; ++lane) {
            Point p{coord(rng), coord(rng), coord(rng)};
            if (!points.empty() && lane%2==0) p=points[(batch*7+lane)%points.size()];
            for (int k=0; k<3; ++k) xyz[k][lane]=p[k];
            radii[lane] = batch%3==0 ? tree.r_min : batch%3==1 ? tree.r_max : radius(rng);
        }
        const std::array<FloatVector<>, 3> centers{FloatVector<>(xyz[0]),FloatVector<>(xyz[1]),FloatVector<>(xyz[2])};
        const auto mask=tree.collides_simd_mask(centers, FloatVector<>(radii)).to_array();
        bool any=false;
        for (std::size_t lane=0; lane<FloatVectorWidth; ++lane) {
            const Point q{xyz[0][lane],xyz[1][lane],xyz[2][lane]};
            bool brute=false;
            for (const auto &p : cloud) {
                const auto dx=p[0]-q[0], dy=p[1]-q[1], dz=p[2]-q[2], r=radii[lane]+tree.r_point;
                brute = brute || dx*dx+dy*dy+dz*dz <= r*r;
            }
            require(tree.collides(q,radii[lane])==brute, "Updated scalar differs from brute force");
            require((mask[lane]!=0.F)==brute, "Updated SIMD lane differs from brute force");
            require(rebuilt.collides(q,radii[lane])==brute, "Full rebuild differs from brute force");
            any = any || brute;
            ++checked;
        }
        require(tree.collides_simd(centers,FloatVector<>(radii))==any, "Aggregate SIMD differs from brute force");
    }
    require(tree.is_valid(), "Invalid arena offsets");
}

int main() {
    std::mt19937 rng(68123);
    std::uniform_real_distribution<float> coord(-1.F,1.F);
    for (const int count : {0,1,7,8,9,129,1024}) {
        std::vector<Point> points;
        for (int i=0;i<count;++i) points.push_back({coord(rng),coord(rng),coord(rng)});
        if (count>8) points[1]=points[0]; // Equal coordinates retain independent IDs.
        std::vector<unsigned char> active(points.size(),1);
        CAPT tree(points,.01F,.15F,.002F,true);
        const auto partition=tree.tests;
        const auto depth=tree.nlog2;
        compare(tree,points,active,rng);
        for (int step=0;step<24;++step) {
            std::vector<uint32_t> remove;
            for (uint32_t id=0;id<active.size();++id)
                if (active[id] && (step==12 || rng()%19==0)) remove.push_back(id);
            std::vector<Point> add;
            for (int i=0;i<(step==12 ? 0 : step%17);++i)
                add.push_back({coord(rng)*3,coord(rng)*3,coord(rng)*3});
            const auto result=tree.update_points(remove,add);
            for (const auto id:remove) active[id]=0;
            for (std::size_t i=0;i<add.size();++i) {
                require(result.added_ids[i]==points.size(),"ID is not stable/monotonic");
                points.push_back(add[i]);active.push_back(1);
            }
            require(result.removed_count==remove.size(),"Wrong removal count");
            require(result.active_points==std::count(active.begin(),active.end(),1),"Wrong active count");
            require(tree.tests==partition && tree.nlog2==depth,"Batch rebuilt the partition");
            compare(tree,points,active,rng);
        }
        const auto before=tree.affordances[0].size();
        const auto noop=tree.update_points({},{});
        require(noop.affected_leaves==0 && tree.affordances[0].size()==before,"No-op modified storage");
        // Every input error must reject the entire mixed batch, including adds.
        for (auto remove : {std::vector<uint32_t>{uint32_t(points.size())}, std::vector<uint32_t>{0,0}}) {
            bool rejected=false;
            try { tree.update_points(remove,{{99.F,99.F,99.F}}); }
            catch (const std::invalid_argument &) { rejected=true; }
            require(rejected,"Invalid IDs accepted");
            compare(tree,points,active,rng);
        }
        bool rejected=false;
        try { tree.update_points({},{{std::numeric_limits<float>::quiet_NaN(),0,0}}); }
        catch (const std::invalid_argument &) { rejected=true; }
        require(rejected,"Nonfinite addition accepted");
        compare(tree,points,active,rng);
        auto copy=tree;
        copy.update_points({},{{99.F,99.F,99.F}});
        require(!tree.collides({99.F,99.F,99.F},.01F),"Snapshot shares mutable geometry");
    }
    // Dense bounded cells exercise deletion of representative-only affordances.
    std::vector<Point> grid;
    for (int x=0;x<6;++x) for (int y=0;y<6;++y) for (int z=0;z<6;++z)
        grid.push_back({x*.015625F,y*.015625F,z*.015625F});
    CAPT dense(grid,.0625F,.125F,0.F,true);
    std::vector<uint32_t> remove;
    for (std::size_t leaf=0;leaf<dense.aabbs.size();++leaf) {
        const auto start=dense.aff_starts[leaf], end=dense.aff_ends[leaf];
        if (end==start+1 && std::isfinite(dense.affordances[0][start].to_array()[0])
            && !std::isfinite(dense.affordances[0][start].to_array()[1])) {
            const Point rep{dense.affordances[0][start].to_array()[0],dense.affordances[1][start].to_array()[0],
                            dense.affordances[2][start].to_array()[0]};
            remove.push_back(uint32_t(std::find(grid.begin(),grid.end(),rep)-grid.begin()));
        }
    }
    std::sort(remove.begin(),remove.end());remove.erase(std::unique(remove.begin(),remove.end()),remove.end());
    require(!remove.empty(),"Representative pruning fixture did not prune");
    std::vector<unsigned char> active(grid.size(),1);
    const auto recovered=dense.update_points(remove,{});
    require(recovered.recovered_leaves>0,"Representative deletion did not recover candidates");
    for (auto id:remove) active[id]=0;
    compare(dense,grid,active,rng);
    // Query inside bounded cells, rather than only at median split planes.
    std::size_t interiors=0;
    for (const auto &cell : dense.updates->cells) {
        Point q;
        bool interior=true;
        for (int k=0;k<3;++k) {
            interior = interior && std::isfinite(cell.lower[k]) && std::isfinite(cell.upper[k])
                                && cell.lower[k]<cell.upper[k];
            q[k]=.5F*cell.lower[k]+.5F*cell.upper[k];
        }
        if (!interior) continue;
        ++interiors;
        bool brute=false;
        for (std::size_t id=0;id<grid.size();++id) if (active[id]) {
            const auto dx=grid[id][0]-q[0],dy=grid[id][1]-q[1],dz=grid[id][2]-q[2];
            brute = brute || dx*dx+dy*dy+dz*dz<=dense.r_min*dense.r_min;
        }
        require(dense.collides(q,dense.r_min)==brute,"Representative recovery missed cell interior");
    }
    require(interiors>0,"Recovery fixture has no queryable bounded cell interiors");
    // Tangency, all-delete, previously empty infinite leaves, and duplicates.
    CAPT boundary({{0,0,0}},.125F,.125F,.125F,true);
    require(boundary.collides({.25F,0,0},.125F),"Initial tangency missed");
    boundary.update_points({0},{{1,0,0},{1,0,0}});
    require(boundary.collides({1.25F,0,0},.125F),"Added tangency missed");
    boundary.update_points({1},{});
    require(boundary.collides({1,0,0},.125F),"Duplicate point deleted too broadly");
    boundary.update_points({2},{});
    require(!boundary.collides({1,0,0},.125F),"All-delete retains collision");
    CAPT ordinary({{0,0,0},{1,0,0}},.001F,.1F,.002F,true);
    const auto delta=ordinary.update_points({0},{{.05F,0,0}});
    require(delta.recovered_leaves==0 && delta.affected_leaves>0,"Ordinary update searched full neighborhoods");
    // Spatially separated update must leave other leaf ranges untouched.
    std::vector<Point> clusters;
    for (int i=0;i<128;++i) clusters.push_back({float(i/64)*10.F, float(i%64)*.001F, 0});
    CAPT local(clusters,.001F,.01F,.001F,true);
    const auto result=local.update_points({0},{{0,.0005F,0}});
    require(result.affected_leaves<local.aabbs.size(),"Local update touched every leaf");
    std::cout << checked << " batch-update lane queries passed; representative leaves=" << remove.size() << '\n';
}
