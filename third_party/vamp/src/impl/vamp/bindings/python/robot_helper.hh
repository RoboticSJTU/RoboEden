#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <limits>

#include <vamp/planning/phs.hh>
#include <vamp/random/rng.hh>
#include <vamp/random/halton.hh>

#if defined(__x86_64__)
#include <vamp/random/xorshift.hh>
#else
#include <stdexcept>
#endif

#include <vamp/collision/sphere_sphere.hh>
#include <vamp/collision/validity.hh>
#include <vamp/planning/validate.hh>
#include <vamp/planning/simplify.hh>
#include <vamp/planning/plan.hh>
#include <vamp/planning/prm.hh>
#include <vamp/planning/fcit.hh>
#include <vamp/planning/rrtc.hh>
#include <vamp/planning/aorrtc.hh>
#include <vamp/planning/grrtstar.hh>
#include <vamp/vector.hh>

#include <nanobind/nanobind.h>
#include <nanobind/make_iterator.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/eigen/dense.h>
#include <nanobind/ndarray.h>

#define DEFINE_HAS_METHOD(method_name)                                                                       \
    template <typename T, typename = void>                                                                   \
    struct has_##method_name : std::false_type                                                               \
    {                                                                                                        \
    };                                                                                                       \
                                                                                                             \
    template <typename T>                                                                                    \
    struct has_##method_name<T, std::void_t<decltype(T::method_name)>> : std::true_type                      \
    {                                                                                                        \
    };                                                                                                       \
                                                                                                             \
    template <typename T>                                                                                    \
    constexpr bool has_##method_name##_v = has_##method_name<T>::value;

DEFINE_HAS_METHOD(set_lows)
DEFINE_HAS_METHOD(set_highs)
DEFINE_HAS_METHOD(set_radius)

namespace vamp::binding
{
    static constexpr const std::size_t rake = vamp::FloatVectorWidth;

    template <typename Robot, typename = void>
    struct HasLaneMasks : std::false_type {};

    template <typename Robot>
    struct HasLaneMasks<Robot, std::void_t<
        decltype(&Robot::template fkcc_mask<rake>),
        decltype(&Robot::template fkcc_attach_mask<rake>)>> : std::true_type {};

    template <typename Robot>
    struct NDArrayInput
    {
        using Type = nanobind::
            ndarray<FloatT, nanobind::numpy, nanobind::shape<Robot::dimension>, nanobind::device::cpu>;

        using Configuration = typename Robot::Configuration;
        using ConfigurationArray = typename Robot::ConfigurationArray;
        template <std::size_t rake>
        using ConfigurationBlock = typename Robot::template ConfigurationBlock<rake>;

        inline static auto from(const Configuration &c) -> Type
        {
            auto *arr = new FloatT[Robot::dimension];
            auto c_arr = c.to_array();
            for (auto i = 0U; i < Robot::dimension; ++i)
            {
                arr[i] = c_arr[i];
            }

            nanobind::capsule arr_owner(
                arr, [](void *a) noexcept { delete[] reinterpret_cast<FloatT *>(a); });
            return Type(arr, {Robot::dimension}, arr_owner);
        };

        inline static auto to(const Type &a) -> Configuration
        {
            return Configuration(array(a));
        };

        inline static auto array(const Type &a) -> ConfigurationArray
        {
            ConfigurationArray c;
            for (auto i = 0U; i < Robot::dimension; ++i)
            {
                c[i] = a(i);
            }

            return c;
        };

        template <std::size_t rake>
        inline static auto block(const Type &a) -> ConfigurationBlock<rake>
        {
            ConfigurationBlock<rake> out;
            for (auto i = 0U; i < Robot::dimension; ++i)
            {
                out[i] = a(i);
            }

            return out;
        }
    };

    template <typename Robot>
    struct ArrayInput
    {
        using Type = typename Robot::ConfigurationArray;

        using Configuration = typename Robot::Configuration;
        using ConfigurationArray = typename Robot::ConfigurationArray;
        template <std::size_t rake>
        using ConfigurationBlock = typename Robot::template ConfigurationBlock<rake>;

        inline static auto from(const Configuration &c) -> Type
        {
            Type a;
            auto c_arr = c.to_array();
            for (auto i = 0U; i < Robot::dimension; ++i)
            {
                a[i] = c_arr[i];
            }

            return a;
        };

        inline static auto to(const Type &a) -> Configuration
        {
            return Configuration(a);
        };

        inline static auto array(const Type &a) -> ConfigurationArray
        {
            return a;
        }

        template <std::size_t rake>
        inline static auto block(const Type &a) -> ConfigurationBlock<rake>
        {
            ConfigurationBlock<rake> out;
            for (auto i = 0U; i < Robot::dimension; ++i)
            {
                out[i] = a[i];
            }

            return out;
        }
    };

    // Conservative broad phase only. Every possible hit still uses the caller's
    // original, exact sphere/environment predicate, including its boundary rules.
    inline auto filter_pointcloud_candidates(const std::vector<collision::Point>& points,
                                  const std::vector<collision::Point>& centers,
                                  float max_radius, float point_radius)
        -> std::vector<unsigned char>
    {
        if (points.size() < 256 || centers.size() < 16 ||
            !std::isfinite(max_radius) || max_radius < 0 ||
            !std::isfinite(point_radius) || point_radius < 0) return {};
        float scale = std::max({1.F, max_radius, point_radius});
        for (const auto& cloud : {&points, &centers})
            for (const auto& p : *cloud)
                for (float x : p) {
                    if (!std::isfinite(x)) return {};
                    scale = std::max(scale, std::abs(x));
                }
        // Keep the accelerated domain away from float square overflow. Larger or
        // nonfinite inputs retain the unaccelerated native semantics.
        if (scale > 1.e6F) return {};
        const float query_radius = point_radius + 32.F*std::numeric_limits<float>::epsilon()*scale;
        collision::CAPT tree(centers, query_radius, query_radius, max_radius);
        std::vector<unsigned char> possible(points.size());
        for (std::size_t base=0; base<points.size(); base+=FloatVectorWidth) {
            std::array<std::array<float,FloatVectorWidth>,3> xyz{};
            const auto count = std::min(FloatVectorWidth, points.size()-base);
            for (std::size_t lane=0; lane<FloatVectorWidth; ++lane)
                for (std::size_t axis=0; axis<3; ++axis)
                    xyz[axis][lane] = points[base+std::min(lane,count-1)][axis];
            const auto hit = tree.collides_simd_mask(
                {FloatVector<>(xyz[0]),FloatVector<>(xyz[1]),FloatVector<>(xyz[2])},
                FloatVector<>(query_radius)).to_array();
            for (std::size_t lane=0; lane<count; ++lane) possible[base+lane] = hit[lane] != 0.F;
        }
        return possible;
    }

    template <typename Robot, typename Input>
    struct Helper
    {
        using Type = typename Input::Type;

        using Configuration = typename Robot::Configuration;

        using EnvironmentInput = vamp::collision::Environment<float>;
        using EnvironmentVector = vamp::collision::Environment<vamp::FloatVector<rake>>;

        using Path = vamp::planning::Path<Robot>;
        using PlanningResult = vamp::planning::PlanningResult<Robot>;
        using Roadmap = vamp::planning::Roadmap<Robot>;

        using RNG = vamp::rng::RNG<Robot>;

        template <typename Planner, typename Settings>
        struct PlannerHelper
        {
            inline static auto single(
                const Type &start,
                const Type &goal,
                const EnvironmentInput &environment,
                const Settings &settings,
                typename RNG::Ptr rng) -> PlanningResult
            {
                return Planner::solve(
                    Input::to(start), Input::to(goal), EnvironmentVector(environment), settings, rng);
            }

            inline static auto multi(
                const Type &start,
                const std::vector<Type> &goals,
                const EnvironmentInput &environment,
                const Settings &settings,
                typename RNG::Ptr rng) -> PlanningResult
            {
                std::vector<Configuration> goals_v;
                goals_v.reserve(goals.size());

                for (const auto &goal : goals)
                {
                    goals_v.emplace_back(Input::to(goal));
                }

                return Planner::solve(
                    Input::to(start), goals_v, EnvironmentVector(environment), settings, rng);
            }

            inline static auto roadmap(
                const Type &start,
                const Type &goal,
                const EnvironmentInput &environment,
                const Settings &settings,
                typename RNG::Ptr rng) -> Roadmap
            {
                return Planner::build_roadmap(
                    Input::to(start), Input::to(goal), EnvironmentVector(environment), settings, rng);
            }
        };

        using PRM = PlannerHelper<
            vamp::planning::PRM<Robot, rake, Robot::resolution>,
            vamp::planning::RoadmapSettings<vamp::planning::PRMStarNeighborParams>>;

        using RRTC =
            PlannerHelper<vamp::planning::RRTC<Robot, rake, Robot::resolution>, vamp::planning::RRTCSettings>;

        using FCIT = PlannerHelper<
            vamp::planning::FCIT<Robot, rake, Robot::resolution>,
            vamp::planning::RoadmapSettings<vamp::planning::FCITStarNeighborParams>>;

        using AORRTC = PlannerHelper<
            vamp::planning::AORRTC<Robot, rake, Robot::resolution>,
            vamp::planning::AORRTCSettings>;

        using GRRTStar = PlannerHelper<
            vamp::planning::GRRTStar<Robot, rake, Robot::resolution>,
            vamp::planning::GRRTStarSettings>;

        inline static auto fk(const Type &c_in) -> std::vector<vamp::collision::Sphere<float>>
        {
            typename Robot::template Spheres<1> out;
            Robot::template sphere_fk<1>(Input::template block<1>(c_in), out);

            std::vector<vamp::collision::Sphere<float>> result(Robot::n_spheres);
            for (auto i = 0U; i < Robot::n_spheres; ++i)
            {
                result[i] = vamp::collision::Sphere<float>{
                    out.x[{i, 0}], out.y[{i, 0}], out.z[{i, 0}], out.r[{i, 0}]};
            }

            return result;
        }

        inline static auto debug(const Type &c_in, const EnvironmentInput &environment) ->
            typename Robot::Debug
        {
            return Robot::fkcc_debug(EnvironmentVector(environment), Input::template block<rake>(c_in));
        }

        inline static auto
        validate(const Type &c_in, const EnvironmentInput &environment, bool check_bounds = false) -> bool
        {
            auto configuration = Input::to(c_in);
            auto copy = configuration.trim();
            Robot::descale_configuration(copy);

            const bool in_bounds = (copy <= 1.F).all() and (copy >= 0.F).all();

            return (not check_bounds or in_bounds) and
                   vamp::planning::validate_motion<Robot, rake, 1>(
                       configuration, configuration, EnvironmentVector(environment));
        }

        inline static auto validate_motion(
            const Type &c_in,
            const Type &c_out,
            const EnvironmentInput &environment,
            bool check_bounds = false) -> bool
        {
            auto configuration_in = Input::to(c_in);
            auto copy_in = configuration_in.trim();
            Robot::descale_configuration(copy_in);

            const bool in_bounds_in = (copy_in <= 1.F).all() and (copy_in >= 0.F).all();

            auto configuration_out = Input::to(c_out);
            auto copy_out = configuration_out.trim();
            Robot::descale_configuration(copy_out);

            const bool in_bounds_out = (copy_out <= 1.F).all() and (copy_out >= 0.F).all();

            return (not check_bounds or (in_bounds_in and in_bounds_out)) and
                   vamp::planning::validate_motion<Robot, rake, 1>(
                       configuration_in, configuration_out, EnvironmentVector(environment));
        }

        inline static auto simplify(
            const Path &path,
            const EnvironmentInput &environment,
            const vamp::planning::SimplifySettings &settings,
            typename RNG::Ptr rng) -> PlanningResult
        {
            return vamp::planning::simplify<Robot, rake, Robot::resolution>(
                path, EnvironmentVector(environment), settings, rng);
        }

        inline static auto eefk(const Type &start) -> Eigen::Matrix4f
        {
            return Robot::eefk(Input::array(start)).matrix();
        }

        inline static auto filter_self_from_pointcloud(
            const std::vector<collision::Point> &pc,
            float point_radius,
            const Type &c_in,
            const EnvironmentInput &environment) -> std::vector<collision::Point>
        {
            // Preserve scalar robot-sphere arithmetic and ordered point output.
            EnvironmentVector ev(environment);

            typename Robot::template Spheres<1> out;
            Robot::template sphere_fk<1>(Input::template block<1>(c_in), out);

            // Index sphere centers with the largest radius as a conservative
            // envelope. SIMD CAPT queries can only skip exact tests on a miss.
            std::vector<collision::Point> centers;
            centers.reserve(Robot::n_spheres + environment.spheres.size());
            float max_radius = 0.F;
            bool supported = true;
            auto add_center = [&](float x, float y, float z, float r) {
                centers.push_back({x, y, z});
                supported = supported and std::isfinite(r) and r >= 0.F;
                max_radius = std::max(max_radius, r);
            };
            for (auto i = 0U; i < Robot::n_spheres; ++i)
                add_center(out.x[{i, 0}], out.y[{i, 0}], out.z[{i, 0}], out.r[{i, 0}]);
            for (const auto &s : environment.spheres)
                add_center(s.x, s.y, s.z, s.r);
            const auto possible = supported ?
                filter_pointcloud_candidates(pc, centers, max_radius, point_radius) :
                std::vector<unsigned char>{};
            const bool only_spheres = environment.capsules.empty() and
                environment.z_aligned_capsules.empty() and environment.cylinders.empty() and
                environment.cuboids.empty() and environment.z_aligned_cuboids.empty() and
                environment.heightfields.empty() and environment.polytopes.empty() and
                environment.pointclouds.empty();

            std::vector<collision::Point> filtered;
            filtered.reserve(pc.size());

            for (std::size_t point_index = 0; point_index < pc.size(); ++point_index)
            {
                const auto &point = pc[point_index];
                const bool sphere_candidate = possible.empty() or possible[point_index];
                if (not sphere_candidate and only_spheres)
                {
                    filtered.emplace_back(point);
                    continue;
                }
                const float x = point[0], y = point[1], z = point[2], r = point_radius;

                bool valid = true;
                for (auto i = 0U; sphere_candidate and i < Robot::n_spheres; ++i)
                {
                    if (collision::sphere_sphere_sql2(
                            out.x[{i, 0}], out.y[{i, 0}], out.z[{i, 0}], out.r[{i, 0}], x, y, z, r) < 0)
                    {
                        valid = false;
                        break;
                    }
                }

                // Environment membership is independent of the robot sphere index.
                // Test it once per surviving point, retaining the original predicate
                // (including primitive/CAPT boundary rules and early exits).
                // With no robot spheres the original loop never queried the environment.
                if constexpr (Robot::n_spheres > 0)
                {
                    if (valid and sphere_environment_in_collision<>(ev, x, y, z, r))
                    {
                        valid = false;
                    }
                }

                if (valid)
                {
                    filtered.emplace_back(point);
                }
            }

            return filtered;
        }
    };

    template <typename Robot>
    inline auto init_robot(nanobind::module_ &pymodule) -> nanobind::module_
    {
        namespace nb = nanobind;
        using namespace nb::literals;

        using NA = NDArrayInput<Robot>;
        using CA = ArrayInput<Robot>;
        using NDArray = typename NA::Type;
        using Array = typename CA::Type;
        using HPN = Helper<Robot, NA>;
        using HPA = Helper<Robot, CA>;

        auto submodule = pymodule.def_submodule(Robot::name, "Robot-specific submodule");

        submodule.def(
            "dimension",
            []() { return Robot::dimension; },
            "Dimension of configuration space for this robot.");
        submodule.def(
            "resolution",
            []() { return Robot::resolution; },
            "Collision checking resolution for this robot.");
        submodule.def(
            "n_spheres", []() { return Robot::n_spheres; }, "Number of spheres in robot collision model.");
        submodule.def(
            "space_measure", []() { return Robot::space_measure(); }, "Measure of robot's C-space.");
        submodule.def(
            "min_max_radii",
            []() -> std::pair<float, float> { return {Robot::min_radius, Robot::max_radius}; },
            "Minimum and maximum radii sizes of robot spheres.");
        submodule.def(
            "joint_names", []() { return Robot::joint_names; }, "Joint names for the robot in order of DoF");
        submodule.def("end_effector", []() { return Robot::end_effector; }, "End-effector frame name.");

        submodule.def(
            "upper_bounds",
            []() -> NDArray
            {
                std::array<float, Robot::dimension> ones;
                ones.fill(1.0f);
                auto one_v = typename Robot::Configuration(ones);
                Robot::scale_configuration(one_v);
                return NA::from(one_v);
            });
        submodule.def(
            "lower_bounds",
            []() -> NDArray
            {
                std::array<float, Robot::dimension> zeros;
                zeros.fill(0.0f);
                auto zero_v = typename Robot::Configuration(zeros);
                Robot::scale_configuration(zero_v);
                return NA::from(zero_v);
            });
        using RNG = vamp::rng::RNG<Robot>;
        nb::class_<typename RNG::Ptr>(submodule, "RNG", "RNG for robot configurations.")
            .def(
                "reset",
                [](typename RNG::Ptr rng) { rng->reset(); },
                "Reset the RNG to initial state and seed.")
            .def(
                "next",
                [](typename RNG::Ptr rng) -> NDArray { return NA::from(rng->next()); },
                "Sample the next configuration. Modifies internal RNG state.")
            .def(
                "skip",
                [](typename RNG::Ptr rng, std::size_t n)
                {
                    for (auto i = 0U; i < n; ++i)
                    {
                        rng->next();
                    }
                },
                "Skip the next n iterations.");

        using PHS = vamp::planning::ProlateHyperspheroid<Robot>;
        nb::class_<PHS>(submodule, "ProlateHyperspheroid", "Prolate Hyperspheroid for Robot.")
            .def(
                "__init__",
                [](PHS *t, const NDArray &a, const NDArray &b) { new (t) PHS(NA::to(a), NA::to(b)); },
                "Construct from two loci.")
            .def("set_transverse_diameter", &PHS::set_transverse_diameter)
            .def("transform", &PHS::transform);

        submodule.def(
            "halton",
            []() -> typename RNG::Ptr { return std::make_shared<vamp::rng::Halton<Robot>>(); },
            "Creates a new Halton sampler.");

        submodule.def(
            "phs_sampler",
            [](const planning::ProlateHyperspheroid<Robot> &phs, typename RNG::Ptr rng) -> typename RNG::Ptr
            { return std::make_shared<planning::ProlateHyperspheroidRNG<Robot>>(phs, rng); },
            "Creates a new PHS sampler.");

#if defined(__x86_64__)
        submodule.def(
            "xorshift",
            []() -> typename RNG::Ptr { return std::make_shared<vamp::rng::XORShift<Robot>>(); },
            "Creates a new XORShift sampler.");
#else
        submodule.def(
            "xorshift", []() { throw std::runtime_error("XORShift is not supported on non-x86 systems!"); });
#endif

        using Path = vamp::planning::Path<Robot>;
        nb::class_<Path>(submodule, "Path", "Path in configuration space represented as discrete waypoints.")
            .def(nb::init<>(), "Default constructor, creates empty path.")
            .def(
                "__len__",
                [](const Path &p) { return p.size(); },
                "Return the number of waypoints in the path.")
            .def(
                "__getitem__",
                [](const Path &p, std::size_t i) -> NDArray { return NA::from(p[i]); },
                "Get the i-th configuration in the path.")
            .def(
                "__setitem__",
                [](Path &p, std::size_t i, const NDArray &c) { p[i] = NA::to(c); },
                "Set the i-th configuration of the the path.")
            .def(
                "append",
                [](Path &p, const NDArray &c) { p.emplace_back(NA::to(c)); },
                "Append a configuration to the end of this path.")
            .def(
                "insert",
                [](Path &p, std::size_t i, const NDArray &c) { p.insert(p.cbegin() + i, NA::to(c)); },
                "Append a configuration to the end of this path.")
            .def(
                "__setitem__",
                [](Path &p, std::size_t i, const Array &c) { p[i] = CA::to(c); },
                "Set the i-th configuration of the the path.")
            .def(
                "append",
                [](Path &p, const Array &c) { p.emplace_back(CA::to(c)); },
                "Append a configuration to the end of this path.")
            .def(
                "insert",
                [](Path &p, std::size_t i, const Array &c) { p.insert(p.cbegin() + i, CA::to(c)); },
                "Append a configuration to the end of this path.")
            .def("cost", &Path::cost, "Compute the total path length (by the l2-norm) of the path.")
            .def(
                "subdivide",
                &Path::subdivide,
                "Subdivide the path by inserting a configuration at the midpoint of all existing segments.")
            .def(
                "interpolate_to_resolution",
                &Path::interpolate_to_resolution,
                "Refine the path by interpolating all segments up to the resolution provided.")
            .def(
                "interpolate_to_n_states",
                &Path::interpolate_to_n_states,
                "Refine the path by interpolating to n states as even as possible.")
            .def(
                "validate",
                [](Path &p, const typename HPN::EnvironmentInput &e)
                {
                    const typename HPN::EnvironmentVector ev(e);
                    return p.template validate<rake>(ev);
                },
                "Validate the path in an environment.")
            .def(
                "numpy",
                [](const Path &p) noexcept
                {
                    auto *path_arr = new FloatT
                        [Robot::dimension * p.size() +
                         (Robot::Configuration::num_scalars_rounded - Robot::dimension)];
                    for (auto i = 0U; i < p.size(); ++i)
                    {
                        p[i].to_array_unaligned(path_arr + i * Robot::dimension);
                    }

                    nb::capsule arr_owner(
                        path_arr, [](void *a) noexcept { delete[] reinterpret_cast<FloatT *>(a); });
                    return nb::ndarray<nb::numpy, const FloatT, nb::device::cpu>(
                        path_arr, {p.size(), Robot::dimension}, arr_owner);
                },
                "Convert this path to a numpy matrix.");

        nb::class_<typename HPN::PlanningResult>(submodule, "PlanningResult", "Result of a planning query.")
            .def(nb::init<>(), "Empty constructor.")
            .def_prop_ro(
                "solved",
                [](const typename HPN::PlanningResult &p) { return p.path.size() >= 2; },
                "Returns true if solution found.")
            .def_ro("path", &HPN::PlanningResult::path, "The solution path, if the path is found.")
            .def_ro("nanoseconds", &HPN::PlanningResult::nanoseconds, "Nanoseconds taken to find the path.")
            .def_ro(
                "iterations",
                &HPN::PlanningResult::iterations,
                "Number of planner iterations used to find the path.")
            .def_ro("size", &HPN::PlanningResult::size, "Size of the internal planner datastructures.");

        nb::class_<typename HPN::Roadmap>(submodule, "Roadmap", "Undirected graph in configuration space.")
            .def(nb::init<>(), "Empty constructor.")
            .def(
                "__len__",
                [](const typename HPN::Roadmap &r) { return r.vertices.size(); },
                "Return the number of vertices in the roadmap.")
            .def(
                "__getitem__",
                [](const typename HPN::Roadmap &r, std::size_t i) -> NDArray
                { return NA::from(r.vertices[i]); },
                "Get the i-th vertex.")
            .def_ro(
                "vertices", &HPN::Roadmap::vertices, "List of all vertices (configurations) in the roadmap.")
            .def_ro("edges", &HPN::Roadmap::edges, "List of all undirected edge pairs, by vertex index.")
            .def_ro("nanoseconds", &HPN::Roadmap::nanoseconds, "Nanoseconds taken to construct roadmap.")
            .def_ro(
                "iterations", &HPN::Roadmap::iterations, "Number of iterations taken to construct roadmap.");

        // Doesn't have an Array/NDArray interface, so only once
        submodule.def(
            "simplify",
            HPN::simplify,
            "path"_a,
            "environment"_a,
            "settings"_a,
            "rng"_a,
            "Simplification heuristics to post-process a path.");

#define MF(name, func, desc, ...)                                                                            \
    submodule.def(name, HPN::func, ##__VA_ARGS__, desc);                                                     \
    submodule.def(name, HPA::func, ##__VA_ARGS__, desc);

        MF("fk",
           fk,
           "Computes the forward kinematics of the robot. Returns array of all collision sphere positions.",
           "configuration"_a);

        MF("eefk",
           eefk,
           "Computes the forward kinematics of the robot's end-effector. Returns XYZ and a XYZW quaternion.",
           "configuration"_a);

        MF("debug",
           debug,
           "Check which spheres of a robot configuration are in collision.",
           "configuration"_a,
           "environment"_a = vamp::collision::Environment<float>());

        MF("validate",
           validate,
           "Check if a configuration is valid. Returns true if valid.",
           "configuration"_a,
           "environment"_a = vamp::collision::Environment<float>(),
           "check_bounds"_a = false);

        // Unadapted upstream robots retain their scalar API; robot_configs builds
        // generate both mask kernels and expose this overload automatically.
        if constexpr (HasLaneMasks<Robot>::value) {
        submodule.attr("batch_validate_width") = rake;
        submodule.def("validate", [](const nb::ndarray<const float, nb::numpy,
            nb::ndim<2>, nb::device::cpu> &input,
            const vamp::collision::Environment<float> &environment, bool check_bounds) {
            if (input.shape(1) != Robot::dimension)
                throw nb::value_error("Batch configuration must have shape (B, D)");
            if (!environment.cylinders.empty())
                throw nb::value_error("Cylinder collision is not implemented by VAMP");
            if (!environment.polytopes.empty())
                throw nb::value_error("Batch polytope collision requires a SIMD GJK kernel; scalar validate remains supported");
            const auto n = input.shape(0);
            auto *result = new bool[n];
            nb::capsule owner(result, [](void *p) noexcept { delete[] static_cast<bool *>(p); });
            nb::ndarray<nb::numpy, bool> output(result, {n}, owner);
            if (!n) return output;
            // Exactly one scalar-to-vector environment conversion per batch.
            const vamp::collision::Environment<vamp::FloatVector<rake>> env(environment);
            auto values = input.view();
            for (std::size_t offset = 0; offset < n; offset += rake) {
                typename Robot::template ConfigurationBlock<rake> block;
                for (std::size_t j = 0; j < Robot::dimension; ++j) {
                    std::array<float, rake> row_values;
                    for (std::size_t lane = 0; lane < rake; ++lane) {
                        const auto row = std::min(offset + lane, n - 1);
                        const auto value = values(row, j);
                        if (!std::isfinite(value)) throw nb::value_error("Configurations must be finite");
                        row_values[lane] = value;
                    }
                    block[j] = vamp::FloatVector<rake>(row_values);
                }
                auto valid = env.attachments ? Robot::template fkcc_attach_mask<rake>(env, block)
                                             : Robot::template fkcc_mask<rake>(env, block);
                if (check_bounds) {
                    Robot::descale_configuration_block(block);
                    for (std::size_t j = 0; j < Robot::dimension; ++j)
                        valid = valid & (block[j] >= 0.F) & (block[j] <= 1.F);
                }
                const auto flags = valid.to_array();
                for (std::size_t lane = 0; lane < std::min(rake, n-offset); ++lane)
                    result[offset+lane] = flags[lane] != 0.F;
            }
            return output;
        }, "configuration"_a, "environment"_a = vamp::collision::Environment<float>(),
           "check_bounds"_a = false,
           "SIMD across configurations; returns one boolean per input row.");
        }

        MF("validate_motion",
           validate_motion,
           "Check if a configuration is valid. Returns true if valid.",
           "configuration_in"_a,
           "configuration_out"_a,
           "environment"_a = vamp::collision::Environment<float>(),
           "check_bounds"_a = true);

        submodule.def("_filter_rows", [](const nb::ndarray<const float,nb::numpy,nb::shape<-1,3>,nb::c_contig,nb::device::cpu>& cloud,
                      float r, const Array& q, const collision::Environment<float>& env) {
            std::vector<collision::Point> p(cloud.shape(0));
            if (!p.empty()) std::memcpy(p.data(),cloud.data(),p.size()*sizeof(collision::Point));
            const auto filtered=HPA::filter_self_from_pointcloud(p,r,q,env);
            auto *rows=new int64_t[filtered.size()];
            nb::capsule owner(rows,[](void* x) noexcept {delete[] static_cast<int64_t*>(x);});
            size_t j=0;
            for(size_t i=0;i<p.size() && j<filtered.size();++i)
                if (p[i]==filtered[j]) rows[j++]=i;
            if(j!=filtered.size()) throw std::logic_error("Self filter changed point order");
            return nb::ndarray<nb::numpy,int64_t>(rows,{j},owner);
        });
        MF("filter_self_from_pointcloud",
           filter_self_from_pointcloud,
           "Removes points from pointcloud which collide with the robot and environment.",
           "pc"_a,
           "point_radius"_a,
           "configuration"_a,
           "environment"_a = vamp::collision::Environment<float>());

        MF("roadmap",
           PRM::roadmap,
           "PRM roadmap construction.",
           "start"_a,
           "goal"_a,
           "environment"_a,
           "settings"_a,
           "rng"_a);

#define PLANNER(name, func, desc, ...)                                                                       \
    MF(name, func::single, desc, "start"_a, "goal"_a, "environment"_a, "settings"_a, "rng"_a);               \
    MF(name, func::multi, desc, "start"_a, "goal"_a, "environment"_a, "settings"_a, "rng"_a);

        PLANNER("rrtc", RRTC, "RRTConnect");
        PLANNER("prm", PRM, "PRM");
        PLANNER("fcit", FCIT, "FCIT");
        PLANNER("aorrtc", AORRTC, "AORRTC");
        PLANNER("grrtstar", GRRTStar, "GRRTStar");

        if constexpr (has_set_lows_v<Robot>)
        {
            submodule.def("set_lows", &Robot::set_lows, "Set lower bounds.");
        }

        if constexpr (has_set_highs_v<Robot>)
        {
            submodule.def("set_highs", &Robot::set_highs, "Set upper bounds.");
        }

        if constexpr (has_set_radius_v<Robot>)
        {
            submodule.def("set_radius", &Robot::set_radius, "Set radius.");
        }

        return submodule;
    }
}  // namespace vamp::binding
