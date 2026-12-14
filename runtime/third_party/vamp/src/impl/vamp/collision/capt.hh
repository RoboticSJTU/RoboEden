#pragma once

#include <algorithm>
#include <cstdint>
#include <new>
#include <numeric>
#include <limits>
#include <vector>
#include <cmath>
#include <cassert>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <chrono>

#include <pdqsort.h>

#include <vamp/collision/math.hh>
#include <vamp/vector.hh>

namespace vamp::collision
{

    // A 3D cell volume.
    struct Volume
    {
        // The lower bound on the volume contained by the cell of this frame.
        Point lower;
        // The upper bound on the volume contained by the cell of this frame.
        Point upper;

        auto extend(const Point &point) noexcept
        {
            for (auto k = 0u; k < 3; k++)
            {
                lower[k] = std::min(lower[k], point[k]);
                upper[k] = std::max(upper[k], point[k]);
            }
        }

        inline auto contained_by_internal_ball(const Point &p, float r) const noexcept -> float
        {
            assert(distsq_to(p) <= std::numeric_limits<float>::epsilon());
            const float d0 = std::max(p[0] - lower[0], upper[0] - p[0]);
            const float d1 = std::max(p[1] - lower[1], upper[1] - p[1]);
            const float d2 = std::max(p[2] - lower[2], upper[2] - p[2]);
            return (d0 * d0 + d1 * d1 + d2 * d2) <= r;
        }

        inline auto distsq_to(const Point &point) const noexcept -> float
        {
            const float d0 = point[0] - std::clamp(point[0], lower[0], upper[0]);
            const float d1 = point[1] - std::clamp(point[1], lower[1], upper[1]);
            const float d2 = point[2] - std::clamp(point[2], lower[2], upper[2]);

            return d0 * d0 + d1 * d1 + d2 * d2;
        }

        inline auto affords(const Point &point, const float max_affordance_l2) const noexcept -> bool
        {
            return distsq_to(point) <= max_affordance_l2;
        }
    };

    struct SceneIndex;
    struct CAPT
    {
        using FVectorT = FloatVector<>;
        using IVectorT = IntVector<>;

        std::shared_ptr<const SceneIndex> scene;
        bool make_scene(const std::vector<Point>& points, bool updatable);
        auto query_scene(const std::array<FVectorT,3>& centers, FVectorT radii, bool any) const noexcept -> FVectorT;

        // A hacky structure used for unrolling recursive tree construction.
        // Emulates a stack frame.
        struct BuildFrame
        {
            // The index of where this frame's region of the points buffer begins.
            uint32_t points_begin;

            // The number of points visible in `points`.
            // Must be greater than 0.
            uint32_t how_many_points;

            // This frame's index in the test buffer.
            uint32_t i;

            // The points which might collide with the cell containing this frame.
            std::vector<uint32_t> afford;

            // The volume contained by this cell.
            Volume volume;

            // The next dimension to branch on.
            uint8_t d;

            // Validate all invariants of this frame.
            inline auto is_valid() const noexcept -> bool
            {
                for (uint8_t k = 0; k < 3; k++)
                {
                    if (volume.lower[d] > volume.upper[d])
                    {
                        return false;
                    }
                }

                return true;
            }
        };

        inline auto median_partition(
            const std::vector<Point> &points,
            std::vector<uint32_t> &argsort,
            const uint32_t begin,
            const uint32_t end,
            const uint8_t k) -> float
        {
            const auto *const points_ptr = points.data();
            pdqsort_branchless(
                argsort.begin() + begin,
                argsort.begin() + end,
                [k, points_ptr](const uint32_t a, const uint32_t b) noexcept -> bool
                { return points_ptr[a][k] < points_ptr[b][k]; });

            const uint32_t how_many = end - begin;
            const uint32_t middle = begin + how_many / 2;
            return (points[argsort[middle - 1]][k] + points[argsort[middle]][k]) / 2.0;
        }

        inline auto subdivide(
            const std::vector<Point> &points,
            std::vector<uint32_t> &argsort,
            const float max_affordance_l1,
            const float max_affordance_l2,
            const float min_affordance_l2,
            BuildFrame frame) noexcept -> void
        {
            assert(frame.how_many_points != 0);
            if (frame.how_many_points == 1)
            {
                std::vector<uint32_t> candidate_ids;
                uint32_t representative = std::numeric_limits<uint32_t>::max();
                const auto &cell_rep = points[argsort[frame.points_begin]];
                Volume aabb = {cell_rep, cell_rep};
                if (std::isfinite(cell_rep[0]))
                {
                    // don't bother including infinities in our affordance buffers
                    aabb_top.extend(cell_rep);

                    // Representative point of the cell comes first
                    std::array<float, FVectorT::num_scalars> xs = {cell_rep[0]};
                    std::array<float, FVectorT::num_scalars> ys = {cell_rep[1]};
                    std::array<float, FVectorT::num_scalars> zs = {cell_rep[2]};

                    uint8_t j = 1;
                    if (updates) candidate_ids.push_back(argsort[frame.points_begin]);

                    if (!frame.volume.contained_by_internal_ball(cell_rep, min_affordance_l2))
                    {
                        // affordances.reserve(start + frame.afford.size());
                        for (const uint32_t id : frame.afford)
                        {
                            const Point &point = points[id];
                            if (frame.volume.affords(point, max_affordance_l2))
                            {
                                if (updates) candidate_ids.push_back(id);
                                aabb.extend(point);

                                xs[j] = point[0];
                                ys[j] = point[1];
                                zs[j] = point[2];

                                j++;

                                if (j == FVectorT::num_scalars)
                                {
                                    affordances[0].emplace_back(xs);
                                    affordances[1].emplace_back(ys);
                                    affordances[2].emplace_back(zs);
                                    j = 0;
                                }
                            }
                        }
                    }
                    else representative = argsort[frame.points_begin];

                    if (j > 0)
                    {
                        for (uint8_t jj = j; jj < FVectorT::num_scalars; jj++)
                        {
                            // ensure that extra garbage does not result in a false collision
                            xs[jj] = std::numeric_limits<float>::infinity();
                            ys[jj] = std::numeric_limits<float>::infinity();
                            zs[jj] = std::numeric_limits<float>::infinity();
                        }

                        affordances[0].emplace_back(xs);
                        affordances[1].emplace_back(ys);
                        affordances[2].emplace_back(zs);
                    }
                }

                aabbs.emplace_back(aabb);
                aff_starts.emplace_back(affordances[0].size());
                if (updates) {
                    updates->candidate_ids.push_back(std::move(candidate_ids));
                    updates->representatives.push_back(representative);
                }
            }
            else
            {
                const float test = median_partition(
                    points, argsort, frame.points_begin, frame.points_begin + frame.how_many_points, frame.d);
                tests[frame.i] = test;
                assert(test <= frame.volume.upper[frame.d]);
                assert(test >= frame.volume.lower[frame.d]);

                const uint32_t next_width = frame.how_many_points / 2;
                Volume lo_vol = frame.volume;
                Volume hi_vol = frame.volume;
                lo_vol.upper[frame.d] = test;
                hi_vol.lower[frame.d] = test;

                std::vector<uint32_t> hi_afford = std::move(frame.afford);
                std::vector<uint32_t> lo_afford(hi_afford.size(), 0);

                uint32_t hi_len = 0;
                uint32_t lo_len = 0;
                for (const auto idx : hi_afford)
                {
                    if (points[idx][frame.d] <= test + max_affordance_l1)
                    {
                        lo_afford[lo_len++] = idx;
                    }

                    if (points[idx][frame.d] >= test - max_affordance_l1)
                    {
                        hi_afford[hi_len++] = idx;
                    }
                }

                // Both halves of [points_begin, points_begin + how_many_points)
                // are sorted ascending on dimension d, so the points adjacent to
                // the split plane are the lo half's suffix and the hi half's
                // prefix.

                uint32_t new_hi_begin = frame.points_begin + next_width;
                while (new_hi_begin > frame.points_begin and
                       points[argsort[new_hi_begin - 1]][frame.d] >= test - max_affordance_l1 and
                       std::isfinite(points[argsort[new_hi_begin - 1]][frame.d]))
                {
                    --new_hi_begin;
                }

                uint32_t new_lo_end = frame.points_begin + next_width;
                while (new_lo_end < frame.points_begin + frame.how_many_points and
                       points[argsort[new_lo_end]][frame.d] <= test + max_affordance_l1 and
                       std::isfinite(points[argsort[new_lo_end]][frame.d]))
                {
                    ++new_lo_end;
                }

                uint32_t num_new_hi = (frame.points_begin + next_width) - new_hi_begin;
                uint32_t num_new_lo = new_lo_end - (frame.points_begin + next_width);

                hi_afford.resize(hi_len + num_new_hi);
                std::copy(
                    argsort.begin() + new_hi_begin,
                    argsort.begin() + frame.points_begin + next_width,
                    hi_afford.begin() + hi_len);
                lo_afford.resize(lo_len + num_new_lo);
                std::copy(
                    argsort.begin() + frame.points_begin + next_width,
                    argsort.begin() + new_lo_end,
                    lo_afford.begin() + lo_len);

                const uint8_t next_d = (frame.d + 1) % 3;
                subdivide(
                    points,
                    argsort,
                    max_affordance_l1,
                    max_affordance_l2,
                    min_affordance_l2,
                    BuildFrame{
                        frame.points_begin,
                        next_width,
                        2 * frame.i + 1,
                        std::move(lo_afford),
                        std::move(lo_vol),
                        next_d});

                subdivide(
                    points,
                    argsort,
                    max_affordance_l1,
                    max_affordance_l2,
                    min_affordance_l2,
                    BuildFrame{
                        frame.points_begin + next_width,
                        next_width,
                        2 * frame.i + 2,
                        std::move(hi_afford),
                        std::move(hi_vol),
                        next_d});
            }
        }

        // Construct a new affordance tree.
        //
        // Inputs
        // - `points`: buffer filled with 3-dimensional points. All these points will be included in the tree.
        // - `r_min`: The minimum radius that queries to this tree will request, inclusive.
        // - `r_max`: The maximum radius-squared that queries to this tree will request, inclusive.
        // - `r_point`: The radius to associate with each point in the tree.
        CAPT(
            const std::vector<Point> &points,
            const float r_min,
            const float r_max,
            const float r_point,
            const bool updatable = false)
          : r_min{r_min}, r_max{r_max}, r_point{r_point}
        {
            if (updatable) {
                if (!std::isfinite(r_min) || !std::isfinite(r_max) || !std::isfinite(r_point)
                    || r_min < 0 || r_max < r_min || r_point < 0 || !std::isfinite(r_max+r_point))
                    throw std::invalid_argument("Invalid CAPT radius range");
                for (const auto &p : points)
                    for (const float x : p)
                        if (!std::isfinite(x)) throw std::invalid_argument("Points must be finite");
            }
            if (points.size() >= 2 && make_scene(points,updatable)) return;
            const float max_affordance_l1 = r_max + r_point;
            const float max_affordance_l2 = max_affordance_l1 * max_affordance_l1;
            const float min_affordance_l2 = (r_min + r_point) * (r_min + r_point);

            // calculate nlog2 by rounding how_many up to the next power of 2
            nlog2 = 0;
            while ((1u << static_cast<std::size_t>(nlog2)) < points.size())
            {
                nlog2++;
            }

            // Temp buffer to pad out to a power of 2
            // possible optimization: take ownership of passed-in points, then realloc to avoid a memcpy
            const std::size_t pow2_size = (1u << static_cast<std::size_t>(nlog2));
            std::vector<Point> points2 = points;
            points2.reserve(pow2_size);
            points2.insert(
                points2.end(),
                pow2_size - points2.size(),
                Point{
                    std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::infinity()});

            aabb_top = {
                {std::numeric_limits<float>::infinity(),
                 std::numeric_limits<float>::infinity(),
                 std::numeric_limits<float>::infinity()},
                {-std::numeric_limits<float>::infinity(),
                 -std::numeric_limits<float>::infinity(),
                 -std::numeric_limits<float>::infinity()}};

            tests.reserve(points2.size());
            tests.insert(tests.end(), points2.size() - 1, std::numeric_limits<float>::quiet_NaN());

            aff_starts.reserve(points2.size() + 1);
            aff_starts.emplace_back(0);

            affordances[0].reserve(points2.size() * 100);
            affordances[1].reserve(points2.size() * 100);
            affordances[2].reserve(points2.size() * 100);

            std::vector<uint32_t> argsort;
            argsort.resize(points2.size());
            std::iota(argsort.begin(), argsort.end(), 0);

            if (updatable) updates.emplace();

            subdivide(
                points2,
                argsort,
                max_affordance_l1,
                max_affordance_l2,
                min_affordance_l2,
                BuildFrame{
                    0u,
                    static_cast<uint32_t>(points2.size()),
                    0u,
                    {},
                    {{-std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity()},
                     {std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::infinity()}},
                    0u});
            if (updatable) enable_updates(points);
        }

        struct UpdateResult
        {
            std::vector<uint32_t> added_ids;
            std::size_t removed_count = 0, affected_leaves = 0, active_points = 0;
            std::size_t recovered_leaves = 0;
            uint64_t nanoseconds = 0;
        };

        // The partition is immutable. Mutable leaves use independent arena
        // ranges rather than packed prefix offsets. IDs are never recycled.
        auto edit_scene(const std::vector<uint32_t>& removed,const std::vector<Point>& added) -> UpdateResult;
        struct UpdateIndex
        {
            std::vector<Point> points;
            std::vector<unsigned char> active;
            std::vector<std::vector<uint32_t>> owned;
            std::vector<std::vector<uint32_t>> candidate_ids;
            std::vector<uint32_t> representatives;
            std::vector<Volume> cells;
            std::vector<uint32_t> capacities;
            std::multimap<uint32_t, uint32_t> free_ranges;
            std::size_t active_count = 0;
        };

        auto leaf_for(const Point &p) const noexcept -> std::size_t
        {
            std::size_t i = 0;
            for (uint8_t depth = 0; depth < nlog2; ++depth)
                i = 2 * i + 1 + (p[depth % 3] >= tests[i]);
            return i - tests.size();
        }

        auto enable_updates(const std::vector<Point> &points) -> void
        {
            if (!updates || updates->candidate_ids.size() != aabbs.size() || !updates->owned.empty())
                throw std::logic_error("CAPT update metadata must be captured during construction");
            if (points.size() >= std::numeric_limits<uint32_t>::max())
                throw std::invalid_argument("Too many point IDs");
            for (const auto &p : points)
                for (const float x : p)
                    if (!std::isfinite(x)) throw std::invalid_argument("Points must be finite");
            auto &u = *updates;
            u.points = points;
            u.active.assign(points.size(), 1);
            u.active_count = points.size();
            u.owned.resize(aabbs.size());
            u.cells.resize(aabbs.size());
            u.capacities.resize(aabbs.size());
            aff_ends.assign(aff_starts.begin() + 1, aff_starts.end());
            for (std::size_t i = 0; i < aabbs.size(); ++i)
                u.capacities[i] = aff_ends[i] - aff_starts[i];
            const auto inf = std::numeric_limits<float>::infinity();
            auto visit = [&](auto &&self, std::size_t i, uint8_t depth, Volume cell) -> void {
                if (depth == nlog2) { u.cells[i - tests.size()] = cell; return; }
                auto lo = cell, hi = cell;
                lo.upper[depth % 3] = tests[i];
                hi.lower[depth % 3] = tests[i];
                self(self, 2 * i + 1, depth + 1, lo);
                self(self, 2 * i + 2, depth + 1, hi);
            };
            visit(visit, 0, 0, {{-inf, -inf, -inf}, {inf, inf, inf}});
            for (std::size_t id = 0; id < points.size(); ++id)
                u.owned[leaf_for(points[id])].push_back(uint32_t(id));
        }

        auto update_points(const std::vector<uint32_t> &remove_ids,
                           const std::vector<Point> &add_points) -> UpdateResult
        {
            const auto began = std::chrono::steady_clock::now();
            if (scene) return edit_scene(remove_ids,add_points);
            if (!updates) throw std::invalid_argument("CAPT is not updatable");
            auto &u = *updates;
            // Validate the entire batch before changing any geometry or IDs.
            auto removed = remove_ids;
            std::sort(removed.begin(), removed.end());
            if (std::adjacent_find(removed.begin(), removed.end()) != removed.end())
                throw std::invalid_argument("Duplicate removal ID");
            for (const auto id : removed)
                if (id >= u.points.size() || !u.active[id])
                    throw std::invalid_argument("Removal ID is unknown or already deleted");
            if (add_points.size() >= std::numeric_limits<uint32_t>::max() - u.points.size())
                throw std::invalid_argument("Point ID space exhausted");
            for (const auto &p : add_points)
                for (const float x : p)
                    if (!std::isfinite(x)) throw std::invalid_argument("Points must be finite");
            UpdateResult result;
            result.removed_count = removed.size();
            if (removed.empty() && add_points.empty()) {
                result.active_points = u.active_count;
                return result;
            }
            // A conservative cube covers the ball of influence. Double bounds
            // and outward padding avoid excluding cells through float roundoff.
            const double radius = std::nextafter(r_max + r_point, std::numeric_limits<float>::infinity());
            std::vector<unsigned char> dirty(aabbs.size(), 0);
            std::vector<unsigned char> appended(aabbs.size(), 0);
            std::vector<unsigned char> delete_done(2 * aabbs.size() - 1, 0);
            std::vector<std::size_t> touched;
            const auto no_rep = std::numeric_limits<uint32_t>::max();
            auto touch = [&](std::size_t leaf, unsigned char kind) {
                if (!dirty[leaf]) touched.push_back(leaf);
                dirty[leaf] = std::max(dirty[leaf], kind);
            };
            // All deletion flags are visible before visiting any leaf. An
            // already visited subtree can then be skipped for the whole batch.
            std::vector<std::size_t> owned_dirty;
            for (const auto id : removed) {
                u.active[id] = 0;
                owned_dirty.push_back(leaf_for(u.points[id]));
            }
            std::sort(owned_dirty.begin(), owned_dirty.end());
            owned_dirty.erase(std::unique(owned_dirty.begin(), owned_dirty.end()), owned_dirty.end());
            for (const auto leaf : owned_dirty) {
                auto &bucket = u.owned[leaf];
                bucket.erase(std::remove_if(bucket.begin(), bucket.end(), [&](uint32_t id) {
                    return !u.active[id];
                }), bucket.end());
            }
            auto mark_removed = [&](const Point &p) {
                auto visit = [&](auto &&self, std::size_t i, uint8_t depth) -> void {
                    if (delete_done[i]) return;
                    if (depth == nlog2) {
                        const auto leaf = i - tests.size();
                        const auto rep = u.representatives[leaf];
                        if (rep == no_rep) touch(leaf, 1);
                        else if (!u.active[rep]) touch(leaf, 2);
                        delete_done[i] = 1;
                        return;
                    }
                    const auto k = depth % 3;
                    if (double(p[k]) - radius <= tests[i]) self(self, 2*i+1, depth+1);
                    if (double(p[k]) + radius >= tests[i]) self(self, 2*i+2, depth+1);
                    delete_done[i] = delete_done[2*i+1] && delete_done[2*i+2];
                };
                visit(visit, 0, 0);
            };
            for (const auto id : removed) mark_removed(u.points[id]);
            for (const auto &p : add_points) {
                const auto id = uint32_t(u.points.size());
                u.points.push_back(p); u.active.push_back(1);
                u.owned[leaf_for(p)].push_back(id);
                aabb_top.extend(p);
                result.added_ids.push_back(id);
                auto visit = [&](auto &&self, std::size_t i, uint8_t depth) -> void {
                    if (depth == nlog2) {
                        const auto leaf = i - tests.size();
                        const auto rep = u.representatives[leaf];
                        if (rep != no_rep) {
                            if (!u.active[rep]) touch(leaf, 2);
                            return; // A valid certificate already guarantees collision.
                        }
                        if (!u.cells[leaf].affords(p, float(radius*radius))) return;
                        u.candidate_ids[leaf].push_back(id);
                        appended[leaf] = 1;
                        touch(leaf, 1);
                        return;
                    }
                    const auto k = depth % 3;
                    if (double(p[k]) - radius <= tests[i]) self(self, 2*i+1, depth+1);
                    if (double(p[k]) + radius >= tests[i]) self(self, 2*i+2, depth+1);
                };
                visit(visit, 0, 0);
            }
            u.active_count += add_points.size();
            u.active_count -= removed.size();
            for (const auto leaf : touched) {
                auto &candidates = u.candidate_ids[leaf];
                const auto &cell = u.cells[leaf];
                if (dirty[leaf] == 2) {
                    // Only a lost representative needs a neighborhood search
                    // to recover points omitted by the original shortcut.
                    candidates.clear();
                    u.representatives[leaf] = no_rep;
                    auto visit = [&](auto &&self, std::size_t i, uint8_t depth) -> void {
                    if (depth == nlog2) {
                        for (const auto id : u.owned[i - tests.size()]) {
                            const auto &p = u.points[id];
                            if (cell.affords(p, float(radius*radius))) candidates.push_back(id);
                        }
                        return;
                    }
                    const auto k = depth % 3;
                    if (double(cell.lower[k]) - radius <= tests[i]) self(self, 2*i+1, depth+1);
                    if (double(cell.upper[k]) + radius >= tests[i]) self(self, 2*i+2, depth+1);
                    };
                    visit(visit, 0, 0);
                    for (const auto id : u.owned[leaf])
                        if (cell.contained_by_internal_ball(u.points[id], (r_min+r_point)*(r_min+r_point))) {
                            candidates.assign(1, id); u.representatives[leaf] = id; break;
                        }
                    ++result.recovered_leaves;
                } else {
                    const auto end = std::remove_if(candidates.begin(), candidates.end(), [&](uint32_t id) {
                        return !u.active[id];
                    });
                    const bool changed = appended[leaf] || end != candidates.end();
                    candidates.erase(end, candidates.end());
                    if (!changed) continue;
                }
                ++result.affected_leaves;
                const auto blocks = uint32_t((candidates.size() + FVectorT::num_scalars - 1) / FVectorT::num_scalars);
                if (blocks > u.capacities[leaf]) {
                    auto available = u.free_ranges.lower_bound(blocks);
                    uint32_t start, capacity;
                    if (available != u.free_ranges.end()) {
                        capacity = available->first; start = available->second;
                        u.free_ranges.erase(available);
                    } else {
                        capacity = blocks;
                        const auto start64 = affordances[0].size();
                        if (start64 + capacity > std::size_t(std::numeric_limits<int32_t>::max()) / FVectorT::num_scalars)
                            throw std::length_error("CAPT SIMD arena exhausted");
                        start = uint32_t(start64);
                        for (auto &axis : affordances) axis.resize(start64 + capacity);
                    }
                    if (u.capacities[leaf]) u.free_ranges.emplace(u.capacities[leaf], aff_starts[leaf]);
                    aff_starts[leaf] = start;
                    u.capacities[leaf] = capacity;
                }
                const auto inf = std::numeric_limits<float>::infinity();
                Volume aabb{{inf, inf, inf}, {inf, inf, inf}};
                if (!candidates.empty()) aabb = {u.points[candidates[0]], u.points[candidates[0]]};
                for (uint32_t block = 0; block < blocks; ++block) {
                    std::array<std::array<float, FVectorT::num_scalars>, 3> xyz;
                    for (auto &axis : xyz) axis.fill(inf);
                    for (std::size_t lane = 0; lane < FVectorT::num_scalars; ++lane) {
                        const auto j = block * FVectorT::num_scalars + lane;
                        if (j >= candidates.size()) break;
                        const auto &p = u.points[candidates[j]];
                        aabb.extend(p);
                        for (uint8_t k = 0; k < 3; ++k) xyz[k][lane] = p[k];
                    }
                    for (uint8_t k = 0; k < 3; ++k)
                        affordances[k][aff_starts[leaf] + block] = FVectorT(xyz[k]);
                }
                aabbs[leaf] = aabb;
                aff_ends[leaf] = aff_starts[leaf] + blocks;
            }
            result.active_points = u.active_count;
            result.nanoseconds = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - began).count();
            return result;
        }

        //  Test whether a sphere centered at `center` with radius-squared `radius_sq` collides with any
        //  point in this tree.
        //  Returns `true` if in collision and `false` if not.
        [[nodiscard]] auto collides(const Point &center, float r) const noexcept -> bool
        {
            if (scene) return !query_scene({FVectorT(center[0]),FVectorT(center[1]),FVectorT(center[2])},FVectorT(r),true).none();
            // Pad query radii by radius of points.
            r = r + r_point;
            const float radius_sq = r * r;
            if (aabb_top.distsq_to(center) > radius_sq)
            {
                return false;
            }

            std::size_t test_idx = 0;
            for (uint8_t i = 0, k = 0; i < nlog2; i++)
            {
                test_idx = 2 * test_idx + 1 + (center[k] >= tests[test_idx]);
                k = (k + 1) % 3;
            }

            const std::size_t z = test_idx - tests.size();

            if (aabbs[z].distsq_to(center) > radius_sq)
            {
                return false;
            }

            const uint32_t start = aff_starts[z];
            const uint32_t end = updates ? aff_ends[z] : aff_starts[z + 1];

            const auto xc = FVectorT::fill(center[0]);
            const auto yc = FVectorT::fill(center[1]);
            const auto zc = FVectorT::fill(center[2]);
            const auto rc = FVectorT::fill(radius_sq);
            for (uint32_t i = start; i < end; i++)
            {
                const auto distsq =
                    sql2_3(affordances[0][i], affordances[1][i], affordances[2][i], xc, yc, zc);
                if (distsq.test_any_less_equal(rc))
                {
                    return true;
                }
            }

            return false;
        }

        // Determine whether any of a set of spheres collides with a point in this tree.
        //
        // Templates
        //
        // - `FVectorT`: type of a vector of floats
        // - `IVectorT`: type of a vector of integer indexes
        //
        // Inputs
        //
        // - `centers`: (x, y, z) struct-of-arrays of the centers of each sphere.
        // - `radii`: SIMD vector of the radii of each sphere.
        auto collides_simd(const std::array<FVectorT, 3> &centers, FVectorT radii) const noexcept -> bool
        {
            if (scene) return !query_scene(centers,radii,true).none();
            // Pad radii by radius of points.
            radii = radii + r_point;
            // Test against top AABB
            FVectorT inbounds =
                (centers[0] + radii >= aabb_top.lower[0]) & (centers[0] - radii <= aabb_top.upper[0]);

            for (uint8_t k = 1; k < 3; k++)
            {
                inbounds = inbounds & (centers[k] + radii >= aabb_top.lower[k]) &
                           (centers[k] - radii <= aabb_top.upper[k]);
            }

            if (inbounds.none())
            {
                return false;
            }

            IVectorT zs;
            if (nlog2 == 0)
            {
                zs = IVectorT::fill(0);
            }
            else
            {
                FVectorT these_tests = FVectorT::fill(tests[0]);
                FVectorT cmp_results = centers[0].greater_equal(these_tests);
                auto idxs = (cmp_results >> 31U).template as<IVectorT>() + 1;

                // Search downward through the tree, parallel across each point
                for (uint8_t i = 1, k = 1; i < nlog2; i++)
                {
                    these_tests = FVectorT::gather(tests.data(), idxs);
                    cmp_results = centers[k].greater_equal(these_tests);
                    idxs = (idxs << 1U) + (cmp_results >> 31U).template as<IVectorT>() + 1;
                    k = (k + 1) % 3;
                }

                zs = idxs - tests.size();
            }

            IVectorT zs6 = zs * 6;
            const float *const aabb_ptr = &aabbs.front().lower.front();

            const auto rc_sq = radii * radii;

            auto d0 = centers[0] -
                      centers[0].clamp(FVectorT::gather(aabb_ptr, zs6), FVectorT::gather(aabb_ptr, zs6 + 3));
            auto d1 =
                centers[1] -
                centers[1].clamp(FVectorT::gather(aabb_ptr, zs6 + 1), FVectorT::gather(aabb_ptr, zs6 + 4));
            auto d2 =
                centers[2] -
                centers[2].clamp(FVectorT::gather(aabb_ptr, zs6 + 2), FVectorT::gather(aabb_ptr, zs6 + 5));

            auto distsq_to = d0 * d0 + d1 * d1 + d2 * d2;
            inbounds = inbounds & (distsq_to <= rc_sq);
            if (inbounds.none())
            {
                return false;
            }

            // Convert the terminal test indices to reference indices for the affordance buffer
            const auto *affdata = reinterpret_cast<const int32_t *>(aff_starts.data());
            const IVectorT starts_v = IVectorT::gather(affdata, zs);
            const auto *ends_data = updates ? reinterpret_cast<const int32_t *>(aff_ends.data()) : affdata + 1;
            IVectorT ends_v = inbounds.template as<IVectorT>() & IVectorT::gather(ends_data, zs);

            const auto starts = starts_v.to_array();
            const auto ends = ends_v.to_array();

            for (uint8_t j = 0; j < FVectorT::num_scalars; j++)
            {
                const auto xc = centers[0].broadcast(j);
                const auto yc = centers[1].broadcast(j);
                const auto zc = centers[2].broadcast(j);
                const auto rc = rc_sq.broadcast(j);
                for (auto i = starts[j]; i < ends[j]; ++i)
                {
                    const auto distsq =
                        sql2_3(affordances[0][i], affordances[1][i], affordances[2][i], xc, yc, zc);
                    if (distsq.test_any_less_equal(rc))
                    {
                        return true;
                    }
                }
            }

            return false;
        }

        auto collides_simd_mask(const std::array<FVectorT, 3> &centers, FVectorT radii) const noexcept -> FVectorT
        {
            if (scene) return query_scene(centers,radii,false);
            // Pad radii by radius of points.
            radii = radii + r_point;
            // Test against top AABB
            FVectorT inbounds =
                (centers[0] + radii >= aabb_top.lower[0]) & (centers[0] - radii <= aabb_top.upper[0]);

            for (uint8_t k = 1; k < 3; k++)
            {
                inbounds = inbounds & (centers[k] + radii >= aabb_top.lower[k]) &
                           (centers[k] - radii <= aabb_top.upper[k]);
            }

            if (inbounds.none())
            {
                return FVectorT(0.F);
            }

            IVectorT zs;
            if (nlog2 == 0)
            {
                zs = IVectorT::fill(0);
            }
            else
            {
                FVectorT these_tests = FVectorT::fill(tests[0]);
                FVectorT cmp_results = centers[0].greater_equal(these_tests);
                auto idxs = (cmp_results >> 31U).template as<IVectorT>() + 1;

                // Search downward through the tree, parallel across each point
                for (uint8_t i = 1, k = 1; i < nlog2; i++)
                {
                    these_tests = FVectorT::gather(tests.data(), idxs);
                    cmp_results = centers[k].greater_equal(these_tests);
                    idxs = (idxs << 1U) + (cmp_results >> 31U).template as<IVectorT>() + 1;
                    k = (k + 1) % 3;
                }

                zs = idxs - tests.size();
            }

            IVectorT zs6 = zs * 6;
            const float *const aabb_ptr = &aabbs.front().lower.front();

            const auto rc_sq = radii * radii;

            auto d0 = centers[0] -
                      centers[0].clamp(FVectorT::gather(aabb_ptr, zs6), FVectorT::gather(aabb_ptr, zs6 + 3));
            auto d1 =
                centers[1] -
                centers[1].clamp(FVectorT::gather(aabb_ptr, zs6 + 1), FVectorT::gather(aabb_ptr, zs6 + 4));
            auto d2 =
                centers[2] -
                centers[2].clamp(FVectorT::gather(aabb_ptr, zs6 + 2), FVectorT::gather(aabb_ptr, zs6 + 5));

            auto distsq_to = d0 * d0 + d1 * d1 + d2 * d2;
            inbounds = inbounds & (distsq_to <= rc_sq);
            if (inbounds.none())
            {
                return FVectorT(0.F);
            }

            // Convert the terminal test indices to reference indices for the affordance buffer
            const auto *affdata = reinterpret_cast<const int32_t *>(aff_starts.data());
            const IVectorT starts_v = IVectorT::gather(affdata, zs);
            const auto *ends_data = updates ? reinterpret_cast<const int32_t *>(aff_ends.data()) : affdata + 1;
            IVectorT ends_v = inbounds.template as<IVectorT>() & IVectorT::gather(ends_data, zs);

            // Each SIMD lane is a different query configuration. Gather one
            // affordance point per lane; completed lanes use a safe zero index.
            static_assert(sizeof(FVectorT) == sizeof(float) * FVectorT::num_scalars);
            auto cursor = starts_v * int(FVectorT::num_scalars);
            const auto ends = ends_v * int(FVectorT::num_scalars);
            auto hit = FVectorT(0.F);
            while (true)
            {
                auto active = inbounds & ~(cursor == ends).template as<FVectorT>() & ~hit;
                if (active.none()) break;
                auto indices = cursor & active.template as<IVectorT>();
                const auto px = FVectorT::gather(reinterpret_cast<const float *>(affordances[0].data()), indices);
                const auto py = FVectorT::gather(reinterpret_cast<const float *>(affordances[1].data()), indices);
                const auto pz = FVectorT::gather(reinterpret_cast<const float *>(affordances[2].data()), indices);
                hit = hit | (active & (sql2_3(px, py, pz, centers[0], centers[1], centers[2]) <= rc_sq));
                inbounds = active;
                cursor = cursor + 1;
            }
            return hit;
        }

        auto is_valid() const noexcept -> bool
        {
            if (scene) return true;
            if (updates) {
                if (aff_ends.size() != aabbs.size()) return false;
                for (std::size_t i = 0; i < aff_ends.size(); ++i)
                    if (aff_starts[i] > aff_ends[i] || aff_ends[i] > affordances[0].size()) return false;
                return true;
            }
            /// check relative sizing of tests / aff_starts
            if (tests.size() + 2 != aff_starts.size())
            {
                return false;
            }

            // check that we have a power of 2 number of points
            if (((tests.size() + 1) & tests.size()) != 0)
            {
                return false;
            }

            if (aff_starts.back() != affordances[0].size())
            {
                return false;
            }

            if (aff_starts.front() != 0)
            {
                return false;
            }

            for (std::size_t i = 0; i < aff_starts.size() - 1; i++)
            {
                if (aff_starts[i] > aff_starts[i + 1])
                {
                    return false;
                }

                if (aff_starts[i] == aff_starts[i + 1])
                {
                    continue;
                }
            }

            return true;
        }

        // Destroy the affordance tree, freeing all owned memory.
        ~CAPT() = default;

        template <class T>
        struct AlignedAllocator
        {
            using value_type = T;
            inline static constexpr std::align_val_t alignment{32};

            constexpr AlignedAllocator() noexcept = default;
            constexpr AlignedAllocator(const AlignedAllocator &) noexcept = default;

            template <typename U>
            constexpr AlignedAllocator(const AlignedAllocator<U> &) noexcept
            {
            }

            [[nodiscard]] value_type *allocate(std::size_t num_elements)
            {
                if (num_elements > std::numeric_limits<std::size_t>::max() / sizeof(value_type))
                {
                    throw std::bad_array_new_length();
                }

                const auto num_bytes = num_elements * sizeof(value_type);
                return reinterpret_cast<value_type *>(::operator new[](num_bytes, alignment));
            }

            void deallocate(value_type *allocated_ptr, [[maybe_unused]] std::size_t num_allocated_bytes)
            {
                ::operator delete[](allocated_ptr, alignment);
            }
        };

        // The test buffer for this tree.
        // Contains (2 ^ nlog2) - 1 points.
        std::vector<float, AlignedAllocator<float>> tests;

        //  Indexes for the starts of each affordance buffer in `affordances` for the corresponding
        //  point after the outcome of all the tests.
        //  Contains (2 ^ nlog2) + 1 elements.
        //  The last element is not associated with any element but instead is the length of
        //  `affordances` (in terms of the number of floats).
        //  We use `int32_t` instead of `std::size_t` so that we can use the same registers for integer
        //  operations as we do for floats.
        std::vector<uint32_t, AlignedAllocator<uint32_t>> aff_starts;
        std::vector<uint32_t, AlignedAllocator<uint32_t>> aff_ends;
        std::optional<UpdateIndex> updates;

        // The combined affordance buffers for the entire tree.
        // At the start of each affordance buffer, we store 6 floats for the corner point of an axis-aligned
        // bounding box. Contains `aff_starts[2 ^ nlog2]` points, or `4 * aff_starts[2 ^ nlog2] + 6 * 2 ^
        // nlog2` float values.
        std::array<std::vector<FVectorT>, 3> affordances;

        // Axis-aligned bounding boxes for the set of afforded points in each cell.
        std::vector<Volume> aabbs;

        // The AABB containing all points.
        Volume aabb_top;

        // The minimum legal radius for a range query (inclusive).
        float r_min;

        // The maximum legal radius for a range query (inclusive).
        float r_max;

        // The offset radius to use for points in the point cloud.
        float r_point;

        // log-base-2 of the number of points in this tree.
        uint8_t nlog2;
    };  // namespace vamp::collision

}  // namespace vamp::collision
