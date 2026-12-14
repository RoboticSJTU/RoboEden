#pragma once

#include <chrono>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vamp/bindings/python/robot_helper.hh>

namespace vamp::planning
{
// Different goals occupy different SIMD lanes. Trees and NN queries are scalar;
// all endpoint, EXTEND and CONNECT collision checks use lane-local masks.
template <typename Robot, std::size_t W = FloatVectorWidth>
struct BatchRRTC
{
    using Q = typename Robot::Configuration;
    using Clock = std::chrono::steady_clock;
    using Env = collision::Environment<FloatVector<W>>;
    struct Result {
        std::vector<Path<Robot>> paths;
        std::vector<std::size_t> goal_indices;
        std::vector<std::string> statuses;
        std::vector<std::size_t> iterations;
        std::uint64_t nanoseconds = 0, simd_batches = 0, simd_lane_checks = 0;
        std::size_t max_active_lanes = 0, max_active_tasks = 0;
    };
    struct Motion { Q start, goal; std::size_t count = 1; bool valid = true; };
    struct Node { Q q; std::size_t parent; float radius; };
    struct Task {
        std::vector<Node> trees[2];
        bool a_start = false;
        int phase = 0; // 0 direct, 1 EXTEND, 2 CONNECT
        std::size_t nearest = 0, anchor = 0, connect_nearest = 0;
        Q target;
        Motion motion;
    };

    static bool in_bounds(const Q &q) {
        auto normalized = q.trim();
        Robot::descale_configuration(normalized);
        return (normalized >= 0.F).all() && (normalized <= 1.F).all();
    }
    static std::size_t nearest(const std::vector<Node> &tree, const Q &q, Clock::time_point deadline) {
        std::size_t best = 0;
        float distance = std::numeric_limits<float>::infinity();
        for (std::size_t i = 0; i < tree.size(); ++i) {
            if (i % 256 == 0 && Clock::now() >= deadline) return tree.size();
            const float d = tree[i].q.distance(q);
            if (d < distance) { best = i; distance = d; }
        }
        return best;
    }
    // A segment's sample set matches VAMP validate_vector at Robot::resolution,
    // reordered into monotonically increasing interpolation fractions.
    static Motion motion(const Q &a, const Q &b) {
        const float d = a.distance(b);
        const auto n = static_cast<std::size_t>(std::max(std::ceil(d / W * Robot::resolution), 1.F));
        return {a, b, W * n, true};
    }
    static bool check(std::vector<Motion *> &motions, const Env &env,
                      Clock::time_point deadline, Result &result) {
        typename Robot::template ConfigurationBlock<W> block;
        std::array<typename Robot::ConfigurationArray, W> starts, deltas;
        std::array<std::size_t, W> next;
        next.fill(1);
        for (std::size_t i = 0; i < motions.size(); ++i) {
            const auto a = motions[i]->start.to_array();
            const auto b = motions[i]->goal.to_array();
            for (std::size_t j = 0; j < Robot::dimension; ++j) {
                starts[i][j] = a[j]; deltas[i][j] = b[j]-a[j];
            }
        }
        std::size_t cursor = 0;
        while (true) {
            if (Clock::now() >= deadline) return false;
            std::array<typename Robot::ConfigurationArray, W> samples;
            std::array<std::size_t, W> owners;
            std::array<bool, W> included{};
            std::size_t active = 0, tasks = 0;
            while (active < W) {
                bool found = false;
                for (std::size_t attempt = 0; attempt < motions.size(); ++attempt) {
                    const auto i = (cursor+attempt)%motions.size();
                    auto *m = motions[i];
                    if (!m->valid || next[i] > m->count) continue;
                    const float t = static_cast<float>(next[i]++) / m->count;
                    for (std::size_t j = 0; j < Robot::dimension; ++j)
                        samples[active][j] = starts[i][j]+deltas[i][j]*t;
                    owners[active++] = i;
                    if (!included[i]) { included[i] = true; ++tasks; }
                    cursor = (i+1)%motions.size();
                    found = true;
                    break;
                }
                if (!found) break;
            }
            if (!active) return true;
            for (std::size_t j = 0; j < Robot::dimension; ++j) {
                std::array<float, W> values;
                for (std::size_t lane = 0; lane < W; ++lane)
                    values[lane] = samples[std::min(lane, active-1)][j];
                block[j] = FloatVector<W>(values);
            }
            const auto mask = env.attachments ? Robot::template fkcc_attach_mask<W>(env, block) :
                                                Robot::template fkcc_mask<W>(env, block);
            const auto flags = mask.to_array();
            ++result.simd_batches;
            result.simd_lane_checks += active;
            result.max_active_lanes = std::max(result.max_active_lanes, active);
            result.max_active_tasks = std::max(result.max_active_tasks, tasks);
            for (std::size_t lane = 0; lane < active; ++lane)
                if (flags[lane] == 0.F) motions[owners[lane]]->valid = false;
        }
    }
    static Path<Robot> path(const Task &task) {
        Path<Robot> result;
        const auto &a = task.trees[task.a_start ? 0 : 1];
        const auto &b = task.trees[task.a_start ? 1 : 0];
        auto i = task.anchor;
        result.emplace_back(a[i].q);
        while (a[i].parent != i) { i = a[i].parent; result.emplace_back(a[i].q); }
        std::reverse(result.begin(), result.end());
        i = task.connect_nearest;
        // The final CONNECT node coincides with the anchor.
        while (b[i].parent != i) { i = b[i].parent; result.emplace_back(b[i].q); }
        if (!task.a_start) std::reverse(result.begin(), result.end());
        return result;
    }
    static Result solve(const Q &start, const std::vector<Q> &goals, const Env &env,
                        const RRTCSettings &settings, double seconds,
                        typename rng::RNG<Robot>::Ptr random, const std::vector<std::size_t> &locked,
                        Clock::time_point began) {
        if (!std::isfinite(seconds) || seconds <= 0) throw std::invalid_argument("time_limit must be finite and positive");
        if (!random) throw std::invalid_argument("rng must not be null");
        if (!std::isfinite(settings.range) || settings.range <= 0 || settings.max_samples < 2)
            throw std::invalid_argument("RRTC range must be positive and max_samples >= 2");
        if (!env.polytopes.empty()) throw std::invalid_argument("SIMD batch planning does not support polytopes");
        if (!env.cylinders.empty()) throw std::invalid_argument("SIMD batch planning does not support the cylinders collection");
        const double available = std::chrono::duration<double>(Clock::time_point::max()-began).count();
        const auto deadline = seconds >= available ? Clock::time_point::max() :
            began + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
        const auto fixed = start.to_array();
        std::vector<bool> seen(Robot::dimension, false);
        for (auto index : locked) {
            if (index >= Robot::dimension || seen[index])
                throw std::invalid_argument("locked_indices must contain unique in-range indices");
            seen[index] = true;
        }
        for (const auto &goal : goals) {
            const auto values = goal.to_array();
            for (auto index : locked) if (values[index] != fixed[index])
                throw std::invalid_argument("goal locked coordinates must equal start");
        }
        Result out;
        out.statuses.assign(goals.size(), "timed_out");
        out.iterations.assign(goals.size(), 0);
        const auto finish = [&]() { for (auto &s : out.statuses) if (s == "searching") s = "timed_out"; out.nanoseconds = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-began).count(); return out; };
        if (goals.empty()) return finish();
        if (!in_bounds(start)) { out.statuses.assign(goals.size(), "invalid_start"); return finish(); }
        Motion start_motion{start, start, 1, true};
        std::vector<Motion *> start_checks{&start_motion};
        if (!check(start_checks, env, deadline, out)) return finish();
        if (!start_motion.valid) { out.statuses.assign(goals.size(), "invalid_start"); return finish(); }
        std::vector<std::size_t> order(goals.size());
        std::iota(order.begin(), order.end(), 0);
        // Randomized scheduling gives equally acceptable goals no index priority.
        auto seedq = random->next().to_array();
        std::mt19937 shuffle_rng(static_cast<std::uint32_t>(std::hash<float>{}(seedq[0])));
        std::shuffle(order.begin(), order.end(), shuffle_rng);
        std::vector<Task> tasks(goals.size());
        for (std::size_t first = 0; first < order.size(); first += W) {
            std::vector<Motion> endpoints;
            std::vector<std::size_t> indices;
            endpoints.reserve(W);
            for (std::size_t j = first; j < std::min(first+W, order.size()); ++j) {
                const auto i = order[j];
                if (!in_bounds(goals[i])) { out.statuses[i] = "invalid_goal"; continue; }
                endpoints.push_back({goals[i], goals[i], 1, true}); indices.push_back(i);
            }
            if (indices.empty()) continue;
            std::vector<Motion *> checks;
            for (auto &m : endpoints) checks.push_back(&m);
            if (!check(checks, env, deadline, out)) return finish();
            for (std::size_t j = 0; j < indices.size(); ++j) {
                const auto i = indices[j];
                if (!endpoints[j].valid) { out.statuses[i] = "invalid_goal"; continue; }
                auto &task = tasks[i];
                task.trees[0].push_back({start, 0, std::numeric_limits<float>::max()});
                task.trees[1].push_back({goals[i], 0, std::numeric_limits<float>::max()});
                task.a_start = !settings.start_tree_first;
                task.motion = motion(start, goals[i]);
                out.statuses[i] = "searching";
            }
        }
        std::size_t rotation = 0;
        while (Clock::now() < deadline) {
            bool any = false;
            for (std::size_t first = 0; first < order.size(); first += W) {
                if (Clock::now() >= deadline) break;
                std::vector<std::size_t> indices;
                std::vector<Motion *> checks;
                for (std::size_t j = first; j < std::min(first+W, order.size()); ++j) {
                    const auto i = order[(j+rotation)%order.size()];
                    if (out.statuses[i] != "searching") continue;
                    any = true;
                    auto &t = tasks[i];
                    if (t.phase != 0 && t.trees[0].size()+t.trees[1].size() >= settings.max_samples) {
                        out.statuses[i] = "sample_limit"; continue;
                    }
                    if (t.phase == 1) {
                        if (out.iterations[i] >= settings.max_iterations) { out.statuses[i] = "iteration_limit"; continue; }
                        ++out.iterations[i];
                        auto &prior_a = t.trees[t.a_start ? 0 : 1];
                        auto &prior_b = t.trees[t.a_start ? 1 : 0];
                        const float ratio = std::abs(float(prior_a.size())-float(prior_b.size())) / prior_a.size();
                        if (!settings.balance || ratio < settings.tree_ratio) t.a_start = !t.a_start;
                        auto &tree = t.trees[t.a_start ? 0 : 1];
                        auto sample = random->next();
                        auto values = sample.to_array();
                        for (auto index : locked) values[index] = fixed[index];
                        sample = Q(values.data());
                        t.nearest = nearest(tree, sample, deadline);
                        if (t.nearest == tree.size()) return finish();
                        const auto &node = tree[t.nearest];
                        const float distance = node.q.distance(sample);
                        if (settings.dynamic_domain && node.radius < distance) continue;
                        const auto target = distance <= settings.range ? sample : node.q + (sample-node.q)*(settings.range/distance);
                        t.motion = motion(node.q, target);
                    } else if (t.phase == 2) {
                        const auto &tree = t.trees[t.a_start ? 1 : 0];
                        const auto &prior = tree[t.connect_nearest].q;
                        const float distance = prior.distance(t.target);
                        const auto target = distance <= settings.range ? t.target : prior+(t.target-prior)*(settings.range/distance);
                        t.motion = motion(prior, target);
                    }
                    checks.push_back(&t.motion); indices.push_back(i);
                }
                if (checks.empty()) continue;
                if (!check(checks, env, deadline, out)) break;
                for (const auto i : indices) {
                    auto &t = tasks[i];
                    if (t.phase == 0) {
                        if (t.motion.valid) {
                            Path<Robot> p; p.emplace_back(start); p.emplace_back(goals[i]);
                            out.paths.push_back(std::move(p)); out.goal_indices.push_back(i); out.statuses[i] = "success";
                        } else t.phase = 1;
                    } else if (t.phase == 1) {
                        auto &a = t.trees[t.a_start ? 0 : 1];
                        auto &node = a[t.nearest];
                        if (t.motion.valid) {
                            if (settings.dynamic_domain && node.radius != std::numeric_limits<float>::max()) node.radius *= 1+settings.alpha;
                            a.push_back({t.motion.goal, t.nearest, std::numeric_limits<float>::max()});
                            t.anchor = a.size()-1; t.target = t.motion.goal;
                            const auto &other = t.trees[t.a_start ? 1 : 0];
                            t.connect_nearest = nearest(other, t.target, deadline);
                            if (t.connect_nearest == other.size()) return finish();
                            t.phase = 2;
                        } else if (settings.dynamic_domain) {
                            node.radius = node.radius == std::numeric_limits<float>::max() ? settings.radius :
                                std::max(node.radius*(1-settings.alpha), settings.min_radius);
                        }
                    } else {
                        if (!t.motion.valid) { t.phase = 1; continue; }
                        auto &b = t.trees[t.a_start ? 1 : 0];
                        b.push_back({t.motion.goal, t.connect_nearest, std::numeric_limits<float>::max()});
                        t.connect_nearest = b.size()-1;
                        if (t.motion.goal.distance(t.target) < 1e-6F) {
                            out.paths.push_back(path(t)); out.goal_indices.push_back(i); out.statuses[i] = "success";
                        }
                    }
                }
            }
            if (!any) break;
            rotation = (rotation+1)%order.size();
        }
        for (auto &status : out.statuses) if (status == "searching") status = "timed_out";
        return finish();
    }
};
}

namespace vamp::binding {
template <typename Robot> void init_rrtc_batch(nanobind::module_ &module) {
    namespace nb = nanobind;
    using NA = NDArrayInput<Robot>;
    using Batch = planning::BatchRRTC<Robot>;
    using Result = typename Batch::Result;
    using ScalarEnv = collision::Environment<float>;
    using VectorEnv = collision::Environment<FloatVector<rake>>;
    nb::class_<Result>(module, "BatchPlanningResult")
        .def_ro("paths", &Result::paths).def_ro("goal_indices", &Result::goal_indices)
        .def_ro("statuses", &Result::statuses).def_ro("iterations", &Result::iterations)
        .def_ro("nanoseconds", &Result::nanoseconds).def_ro("simd_batches", &Result::simd_batches)
        .def_ro("simd_lane_checks", &Result::simd_lane_checks).def_ro("max_active_lanes", &Result::max_active_lanes)
        .def_ro("max_active_tasks", &Result::max_active_tasks);
    module.def("rrtc_batch", [](const typename NA::Type &start,
        const std::vector<typename Robot::ConfigurationArray> &goals, const ScalarEnv &environment,
        const planning::RRTCSettings &settings, double time_limit, typename rng::RNG<Robot>::Ptr random,
        const std::vector<std::int64_t> &locked_indices) {
        const auto began = Batch::Clock::now();
        if (!std::isfinite(time_limit) || time_limit <= 0) throw std::invalid_argument("time_limit must be finite and positive");
        if (!environment.polytopes.empty()) throw std::invalid_argument("SIMD batch planning does not support polytopes");
        if (!environment.cylinders.empty()) throw std::invalid_argument("SIMD batch planning does not support the cylinders collection");
        std::vector<std::size_t> locked;
        locked.reserve(locked_indices.size());
        for (const auto index : locked_indices) {
            if (index < 0 || static_cast<std::size_t>(index) >= Robot::dimension)
                throw std::invalid_argument("locked_indices must contain unique in-range indices");
            locked.push_back(static_cast<std::size_t>(index));
        }
        std::vector<typename Robot::Configuration> configs;
        configs.reserve(goals.size());
        for (const auto &q : goals) {
            for (const auto value : q) if (!std::isfinite(value)) throw std::invalid_argument("goals must be finite");
            configs.emplace_back(q);
        }
        const auto start_q = NA::to(start);
        for (const auto value : NA::array(start)) if (!std::isfinite(value)) throw std::invalid_argument("start must be finite");
        const VectorEnv vector_env(environment);
        return Batch::solve(start_q, configs, vector_env, settings, time_limit, random, locked, began);
    }, nb::arg("start"), nb::arg("goals"), nb::arg("environment"), nb::arg("settings"),
       nb::arg("time_limit"), nb::arg("rng"), nb::arg("locked_indices") = std::vector<std::int64_t>{}, nb::call_guard<nb::gil_scoped_release>());
}
}
