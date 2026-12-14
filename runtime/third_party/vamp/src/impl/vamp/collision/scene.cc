// Immutable sparse blocks, a bounded distance certificate grid and packet BVH queries.
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vamp/collision/capt.hh>

namespace vamp::collision {
using F = CAPT::FVectorT;
struct Entry {
    Point p;
    uint32_t id;
};
struct Packet {
    F x, y, z;
};
struct Bounds {
    Point lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
    void extend(const Point &p) {
        for (int k = 0; k < 3; k++) {
            lo[k] = std::min(lo[k], p[k]);
            hi[k] = std::max(hi[k], p[k]);
        }
    }
};
struct Chunk {
    Bounds box;
    std::vector<Entry> entries;
    std::vector<Packet> packets;
    // Like drawer_native/bucket.cpp, partition by axis-cycling medians
    // down to a capacity of 64. Keep stable IDs with each point. Each
    // entry occurs once, with no radius-dependent neighbor replication.
    void partition(size_t first, size_t last, unsigned axis = 0) {
        if (last - first <= 64)
            return;
        size_t mid = first + (last - first) / 2;
        std::nth_element(entries.begin() + first, entries.begin() + mid, entries.begin() + last,
                         [axis](const Entry &a, const Entry &b) { return a.p[axis] < b.p[axis]; });
        partition(first, mid, (axis + 1) % 3);
        partition(mid, last, (axis + 1) % 3);
    }
    void pack() {
        partition(0, entries.size());
        for (size_t i = 0; i < entries.size(); i += 8) {
            std::array<float, 8> a, b, c;
            a.fill(INFINITY);
            b.fill(INFINITY);
            c.fill(INFINITY);
            for (size_t j = 0; j < 8 && i + j < entries.size(); j++) {
                const auto &p = entries[i + j].p;
                box.extend(p);
                a[j] = p[0];
                b[j] = p[1];
                c[j] = p[2];
            }
            packets.push_back({F(a), F(b), F(c)});
        }
    }
};
struct Node {
    Bounds box;
    uint32_t next;
    int32_t leaf;
    uint32_t begin = 0, end = 0;
};
static uint32_t grid_key(const Point &p) {
    // Overflow points use a single exact, unbounded fallback block.
    for (float x : p)
        if (!(x >= -1.875f && x < 1.875f))
            return 1u << 21;
    auto code = [](float v) { return unsigned(int(std::floor(v * 32.f)) + 64); };
    return _pdep_u32(code(p[0]), 0x49249) | _pdep_u32(code(p[1]), 0x92492) |
           _pdep_u32(code(p[2]), 0x124924);
}
struct SceneIndex {
    using Block = std::shared_ptr<const Chunk>;
    std::vector<std::pair<uint32_t, Block>> blocks;
    std::vector<Node> tree;
    std::vector<uint32_t> coarse;
    uint32_t next_id = 0;
    size_t count = 0;
    bool editable = false;
    void buckets(uint32_t idx, int block, uint32_t start, uint32_t end) {
        const auto &chunk = *blocks[block].second;
        if (end - start > 64) {
            auto mid = start + (end - start) / 2;
            auto l = uint32_t(tree.size());
            tree.emplace_back();
            buckets(l, block, start, mid);
            auto r = uint32_t(tree.size());
            tree.emplace_back();
            buckets(r, block, mid, end);
            Bounds box = tree[l].box;
            box.extend(tree[r].box.lo);
            box.extend(tree[r].box.hi);
            tree[idx] = {box, uint32_t(tree.size()), -1};
        } else {
            Bounds box;
            if (start == 0 && end == chunk.entries.size())
                box = chunk.box;
            else
                for (auto i = start; i < end; ++i)
                    box.extend(chunk.entries[i].p);
            tree[idx] = {box, idx + 1, block, start, end};
        }
    }
    uint32_t build(int i, int j) {
        auto idx = uint32_t(tree.size());
        tree.emplace_back();
        if (j - i == 1) {
            buckets(idx, i, 0, uint32_t(blocks[i].second->entries.size()));
        } else {
            unsigned a = blocks[i].first, b = blocks[j - 1].first;
            auto mask = 1u << (31 - __builtin_clz(a ^ b));
            int mid = int(std::lower_bound(blocks.begin() + i, blocks.begin() + j, b & ~(mask - 1),
                                           [](const auto &x, unsigned k) { return x.first < k; }) -
                          blocks.begin());
            auto l = build(i, mid), r = build(mid, j);
            Bounds box = tree[l].box;
            box.extend(tree[r].box.lo);
            box.extend(tree[r].box.hi);
            tree[idx] = {box, uint32_t(tree.size()), -1};
        }
        return idx;
    }
    void finish() {
        tree.reserve(2 * blocks.size() + count / 16);
        if (blocks.empty())
            return;
        build(0, blocks.size());
        if (blocks.back().first >= (1u << 21) || count < 4096)
            return;
        // One bit per 1/16 m cube. Dilation by one cell in each dimension gives
        // a conservative empty-space certificate for radii strictly below 1/16 m.
        uint64_t occ[64][64] = {}, tmp[64][64] = {};
        for (auto &b : blocks) {
            auto k = b.first;
            int x = _pext_u32(k, 0x49249) >> 1, y = _pext_u32(k, 0x92492) >> 1,
                z = _pext_u32(k, 0x124924) >> 1;
            occ[z][y] |= uint64_t(1) << x;
        }
        for (int z = 1; z < 63; z++)
            for (int y = 1; y < 63; y++) {
                auto v = occ[z][y - 1] | occ[z][y] | occ[z][y + 1];
                tmp[z][y] = v | (v >> 1) | (v << 1);
            }
        coarse.resize(8192);
        for (int z = 1; z < 63; z++)
            for (int y = 1; y < 63; y++) {
                auto v = tmp[z - 1][y] | tmp[z][y] | tmp[z + 1][y];
                coarse[128 * z + 2 * y] = uint32_t(v);
                coarse[128 * z + 2 * y + 1] = uint32_t(v >> 32);
            }
    }
    Block make_block(std::vector<Entry> &rows) {
        auto block = std::make_shared<Chunk>();
        block->entries = std::move(rows);
        block->pack();
        return block;
    }
    void init(const std::vector<Point> &points, bool update) {
        editable = update;
        std::unordered_map<uint32_t, std::vector<Entry>> groups;
        groups.reserve(points.size() / 16 + 1);
        for (auto &p : points)
            groups[grid_key(p)].push_back({p, next_id++});
        count = points.size();
        blocks.reserve(groups.size());
        for (auto &[k, v] : groups)
            blocks.emplace_back(k, make_block(v));
        std::sort(blocks.begin(), blocks.end(), [](auto &a, auto &b) { return a.first < b.first; });
        finish();
    }
};
bool CAPT::make_scene(const std::vector<Point> &points, bool updatable) {
    if (points.size() >= UINT32_MAX)
        return false;
    for (auto &p : points)
        for (float v : p)
            if (!std::isfinite(v))
                return false;
    auto index = std::make_shared<SceneIndex>();
    index->init(points, updatable);
    nlog2 = 0;
    aabb_top = {index->tree[0].box.lo, index->tree[0].box.hi};
    scene = std::move(index);
    return true;
}
auto CAPT::edit_scene(const std::vector<uint32_t> &removed, const std::vector<Point> &added)
    -> UpdateResult {
    auto start = std::chrono::steady_clock::now();
    if (!scene->editable)
        throw std::invalid_argument("CAPT is not updatable");
    if (added.size() >= UINT32_MAX - scene->next_id)
        throw std::length_error("Point ID exhaustion");
    UpdateResult result;
    if (!removed.empty() || !added.empty()) {
        auto fresh = std::make_shared<SceneIndex>();
        fresh->editable = true;
        fresh->next_id = scene->next_id;
        std::unordered_set<uint32_t> drop(removed.begin(), removed.end());
        if (drop.size() != removed.size())
            throw std::invalid_argument("Duplicate removal ID");
        std::unordered_map<uint32_t, std::vector<Entry>> changes;
        for (auto &p : added) {
            for (float v : p)
                if (!std::isfinite(v))
                    throw std::invalid_argument("Nonfinite point");
            changes[grid_key(p)].push_back({p, fresh->next_id});
            result.added_ids.push_back(fresh->next_id++);
        }
        fresh->blocks.reserve(scene->blocks.size() + changes.size());
        for (auto &[key, block] : scene->blocks) {
            auto &e = block->entries;
            auto touch = changes.find(key) != changes.end();
            if (!touch && !drop.empty())
                for (auto &v : e)
                    if (drop.count(v.id)) {
                        touch = true;
                        break;
                    }
            if (!touch) {
                fresh->blocks.emplace_back(key, block);
                continue;
            }
            auto &rows = changes[key];
            for (auto &v : e)
                if (!drop.erase(v.id))
                    rows.push_back(v);
        }
        if (!drop.empty())
            throw std::invalid_argument("Unknown or inactive point ID");
        result.affected_leaves = changes.size();
        for (auto &[k, v] : changes)
            if (!v.empty())
                fresh->blocks.emplace_back(k, fresh->make_block(v));
        std::sort(fresh->blocks.begin(), fresh->blocks.end(),
                  [](auto &a, auto &b) { return a.first < b.first; });
        fresh->count = scene->count - removed.size() + added.size();
        fresh->finish();
        scene = std::move(fresh);
        if (!scene->tree.empty())
            aabb_top = {scene->tree[0].box.lo, scene->tree[0].box.hi};
    }
    result.removed_count = removed.size();
    result.active_points = scene->count;
    result.nanoseconds =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start)
            .count();
    return result;
}
auto CAPT::query_scene(const std::array<F, 3> &q, F radii, bool any) const noexcept -> F {
    const auto &s = *scene;
    F hit(0.f);
    if (s.tree.empty())
        return hit;
    F r = radii + r_point;
    F active = r >= 0.f;
    if (!s.coarse.empty()) {
        auto axis = [](F x) {
            auto v = _mm256_cvttps_epi32(_mm256_floor_ps(_mm256_mul_ps(x.data[0], _mm256_set1_ps(16.f))));
            return _mm256_min_epi32(
                _mm256_set1_epi32(63),
                _mm256_max_epi32(_mm256_setzero_si256(), _mm256_add_epi32(v, _mm256_set1_epi32(32))));
        };
        auto x = axis(q[0]), y = axis(q[1]), z = axis(q[2]);
        auto ix = _mm256_or_si256(_mm256_srli_epi32(x, 5),
                                  _mm256_or_si256(_mm256_slli_epi32(y, 1), _mm256_slli_epi32(z, 7)));
        auto bits = _mm256_i32gather_epi32(reinterpret_cast<const int *>(s.coarse.data()), ix, 4);
        auto h = _mm256_sllv_epi32(_mm256_set1_epi32(1), _mm256_and_si256(x, _mm256_set1_epi32(31)));
        F empty;
        empty.data[0] =
            _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(bits, h), _mm256_setzero_si256()));
        active = active & ~(empty & (r < .06249f));
        if (active.none())
            return hit;
    }
    F rr = r * r, limit = (r + 1.e-6f) * (r + 1.e-6f);
    for (uint32_t i = 0; i < s.tree.size();) {
        const auto &node = s.tree[i];
        auto &b = node.box;
        auto x = q[0] - q[0].clamp(b.lo[0], b.hi[0]);
        auto y = q[1] - q[1].clamp(b.lo[1], b.hi[1]);
        auto z = q[2] - q[2].clamp(b.lo[2], b.hi[2]);
        auto live = active & ((x * x + y * y + z * z) <= limit);
        if (live.none()) {
            i = node.next;
            continue;
        }
        ++i;
        if (node.leaf < 0)
            continue;
        const auto &leaf = *s.blocks[node.leaf].second;
        unsigned lanes = _mm256_movemask_ps(live.data[0]);
        unsigned mask = 0;
        while (lanes) {
            unsigned j = __builtin_ctz(lanes);
            lanes &= lanes - 1;
            const F px = q[0].broadcast(j), py = q[1].broadcast(j), pz = q[2].broadcast(j),
                    rs = rr.broadcast(j);
            // Boundary packets can straddle two median partitions.
            // Mask their unused lanes so only the chosen leaf contributes.
            for (uint32_t k = node.begin / 8; k <= (node.end - 1) / 8; ++k) {
                const auto &pts = leaf.packets[k];
                auto hits = sql2_3(pts.x, pts.y, pts.z, px, py, pz) <= rs;
                auto bits = unsigned(_mm256_movemask_ps(hits.data[0]));
                if (!bits)
                    continue;
                if (k * 8 < node.begin)
                    bits &= 255u << (node.begin - k * 8);
                if (node.end - k * 8 < 8)
                    bits &= (1u << (node.end - k * 8)) - 1;
                if (bits) {
                    mask |= 1u << j;
                    break;
                }
            }
            if (mask && any)
                break;
        }
        if (mask) {
            F flags;
            flags.data[0] = _mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_and_si256(_mm256_set1_epi32(mask), _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128)),
                _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128)));
            hit = hit | flags;
            active = active & ~hit;
            if (any || active.none())
                break;
        }
    }
    return hit;
}
} // namespace vamp::collision
