#pragma once

#include <deque>
#include "rrtc_batch.hh"

namespace vamp::binding {
// One private snapshot per planning operation. CAPT buffers are copied once;
// attachment poses remain local to this context and must not be queried concurrently.
template <typename Robot> struct CollisionContext {
    static constexpr std::size_t W = rake;
    using Q = typename Robot::Configuration;
    using Block = typename Robot::template ConfigurationBlock<W>;
    using ScalarEnv = collision::Environment<float>;
    using Env = collision::Environment<FloatVector<W>>;
    using Input = nanobind::ndarray<const float, nanobind::numpy, nanobind::ndim<2>, nanobind::device::cpu>;
    Env environment;

    struct Result {
        std::vector<bool> valid;
        std::size_t simd_batches = 0, simd_lane_checks = 0, max_active_segments = 0;
    };

    explicit CollisionContext(const ScalarEnv &source) : environment(checked(source)) {}
    static const ScalarEnv &checked(const ScalarEnv &source) {
        if (!source.polytopes.empty() || !source.cylinders.empty())
            throw std::invalid_argument("SIMD context does not support polytopes or cylinders");
        return source;
    }
    CollisionContext fork(const ScalarEnv &overlay) const {
        if (!overlay.spheres.empty() || !overlay.capsules.empty() ||
            !overlay.z_aligned_capsules.empty() || !overlay.cylinders.empty() ||
            !overlay.cuboids.empty() || !overlay.z_aligned_cuboids.empty() ||
            !overlay.heightfields.empty() || !overlay.polytopes.empty() || !overlay.pointclouds.empty())
            throw std::invalid_argument("A context fork accepts only replacement attachment geometry");
        if (overlay.attachments)
            for (const auto &sphere : overlay.attachments->spheres)
                for (const auto &cloud : environment.pointclouds)
                    if (sphere.r < cloud.r_min || sphere.r > cloud.r_max)
                        throw std::invalid_argument("Attachment radii exceed the base CAPT query range");
        CollisionContext result(*this);
        result.environment.attachments.reset();
        if (overlay.attachments) result.environment.attachments.emplace(*overlay.attachments);
        return result;
    }
    static std::vector<Q> configurations(const Input &input) {
        if (input.shape(1) != Robot::dimension)
            throw std::invalid_argument("Configurations must have shape (B,D)");
        std::vector<Q> result;
        result.reserve(input.shape(0));
        auto values = input.view();
        for (std::size_t i = 0; i < input.shape(0); ++i) {
            typename Robot::ConfigurationArray q;
            for (std::size_t j = 0; j < Robot::dimension; ++j) {
                q[j] = values(i,j);
                if (!std::isfinite(q[j])) throw std::invalid_argument("Configurations must be finite");
            }
            result.emplace_back(q);
        }
        return result;
    }
    auto query(const Block &block) {
        return environment.attachments ? Robot::template fkcc_attach_mask<W>(environment, block)
                                       : Robot::template fkcc_mask<W>(environment, block);
    }
    std::vector<bool> validate(const Input &input) {
        auto states = configurations(input);
        std::vector<bool> result(states.size());
        for (std::size_t offset = 0; offset < states.size(); offset += W) {
            Block block;
            for (std::size_t j = 0; j < Robot::dimension; ++j) {
                std::array<float,W> values;
                for (std::size_t lane = 0; lane < W; ++lane)
                    values[lane] = states[std::min(offset+lane,states.size()-1)].to_array()[j];
                block[j] = FloatVector<W>(values);
            }
            const auto flags = query(block).to_array();
            for (std::size_t lane = 0; lane < W && offset+lane < states.size(); ++lane)
                result[offset+lane] = flags[lane] != 0.F;
        }
        return result;
    }
    Result validate_motions(const Input &starts, const Input &goals) {
        auto a = configurations(starts), b = configurations(goals);
        if (a.size() != b.size()) throw std::invalid_argument("Motion endpoints must have equal batch sizes");
        struct Task { Block samples; Q backstep; std::size_t lane = 0, blocks; };
        std::vector<Task> tasks;
        tasks.reserve(a.size());
        std::deque<std::size_t> queue;
        const auto percents = FloatVector<W>(planning::Percents<W>::percents);
        for (std::size_t i = 0; i < a.size(); ++i) {
            const auto delta = b[i] - a[i];
            const auto n = static_cast<std::size_t>(std::max(std::ceil(delta.l2_norm()/float(W)*Robot::resolution),1.F));
            Task task;
            task.blocks = n;
            task.backstep = delta / (W*n);
            // Preserve upstream validate_vector's sample locations AND float32
            // arithmetic: initial W fractions, then repeated backstep subtraction.
            for (std::size_t j = 0; j < Robot::dimension; ++j)
                task.samples[j] = a[i].broadcast(j) + delta.broadcast(j)*percents;
            tasks.push_back(task);
            queue.push_back(i);
        }
        Result result;
        result.valid.assign(a.size(),true);
        while (!queue.empty()) {
            Block block;
            std::array<typename Robot::ConfigurationArray,W> samples;
            std::array<std::size_t,W> owners;
            std::size_t count = 0;
            while (count < W && !queue.empty()) {
                const auto i = queue.front(); queue.pop_front();
                if (!result.valid[i]) continue;
                auto &task = tasks[i];
                owners[count] = i;
                for (std::size_t j = 0; j < Robot::dimension; ++j)
                    samples[count][j] = task.samples[j].to_array()[task.lane];
                ++count;
                if (++task.lane == W) {
                    task.lane = 0;
                    if (--task.blocks)
                        for (std::size_t j = 0; j < Robot::dimension; ++j)
                            task.samples[j] = task.samples[j] - task.backstep.broadcast(j);
                }
                if (task.blocks) queue.push_back(i);
            }
            if (!count) break;
            std::size_t distinct = 0;
            for (std::size_t lane = 0; lane < count; ++lane) {
                bool seen = false;
                for (std::size_t k = 0; k < lane; ++k) seen |= owners[k] == owners[lane];
                distinct += !seen;
            }
            for (std::size_t j = 0; j < Robot::dimension; ++j) {
                std::array<float,W> values;
                for (std::size_t lane = 0; lane < W; ++lane)
                    values[lane] = samples[std::min(lane,count-1)][j];
                block[j] = FloatVector<W>(values);
            }
            const auto flags = query(block).to_array();
            ++result.simd_batches;
            result.simd_lane_checks += count;
            result.max_active_segments = std::max(result.max_active_segments,distinct);
            for (std::size_t lane = 0; lane < count; ++lane)
                if (flags[lane] == 0.F) result.valid[owners[lane]] = false;
        }
        return result;
    }
};

template <typename Robot> void init_collision_context(nanobind::module_ &module) {
    namespace nb = nanobind;
    using Context = CollisionContext<Robot>;
    using Result = typename Context::Result;
    using Batch = planning::BatchRRTC<Robot>;
    nb::class_<Result>(module,"MotionValidationResult")
        .def_ro("valid",&Result::valid).def_ro("simd_batches",&Result::simd_batches)
        .def_ro("simd_lane_checks",&Result::simd_lane_checks).def_ro("max_active_segments",&Result::max_active_segments);
    nb::class_<Context>(module,"CollisionContext")
        .def(nb::init<const typename Context::ScalarEnv &>())
        .def("fork", &Context::fork, nb::arg("overlay"), nb::call_guard<nb::gil_scoped_release>())
        .def("update_pointcloud", [](Context &self, const std::vector<uint32_t> &remove_ids,
                                     const std::vector<collision::Point> &add_points) {
            if (self.environment.pointclouds.size() != 1)
                throw std::invalid_argument("An updatable context must contain exactly one pointcloud");
            return self.environment.pointclouds.front().update_points(remove_ids, add_points);
        }, nb::arg("remove_ids"), nb::arg("add_points"), nb::call_guard<nb::gil_scoped_release>())
        .def("validate",&Context::validate,nb::call_guard<nb::gil_scoped_release>())
        .def("validate_motions",&Context::validate_motions,nb::call_guard<nb::gil_scoped_release>())
        .def("simplify",[](Context &self,const planning::Path<Robot> &path,
                          const planning::SimplifySettings &settings,typename rng::RNG<Robot>::Ptr random) {
            return planning::simplify<Robot,rake,Robot::resolution>(path,self.environment,settings,random);
        },nb::call_guard<nb::gil_scoped_release>())
        .def("rrtc_batch",[](Context &self,const typename NDArrayInput<Robot>::Type &start,
            const std::vector<typename Robot::ConfigurationArray> &goals,const planning::RRTCSettings &settings,
            double limit,typename rng::RNG<Robot>::Ptr random,const std::vector<std::size_t> &locked) {
            const auto began = Batch::Clock::now();
            std::vector<typename Robot::Configuration> configs;
            for (const auto &q : goals) {
                for (auto value : q) if (!std::isfinite(value)) throw std::invalid_argument("Goals must be finite");
                configs.emplace_back(q);
            }
            for (auto value : NDArrayInput<Robot>::array(start))
                if (!std::isfinite(value)) throw std::invalid_argument("Start must be finite");
            return Batch::solve(NDArrayInput<Robot>::to(start),configs,self.environment,settings,limit,random,locked,began);
        },nb::call_guard<nb::gil_scoped_release>());
}
} // namespace vamp::binding
