#pragma once
#include <array>
#include <vamp/vector.hh>

// Only a coordinate projection: upstream search, FK and collision stay unchanged.
// Python holds a per-model lock while setting fixed values and calling VAMP.
template <typename Base, typename Layout>
struct LockedModel : Base {
    static constexpr auto name = Layout::name;
    static constexpr std::size_t dimension = Layout::indices.size();
    static constexpr std::size_t sample_dimension = dimension;
    static constexpr auto joint_names = Layout::joint_names;
    using Configuration = vamp::FloatVector<dimension>;
    using ConfigurationArray = std::array<vamp::FloatT, dimension>;
    struct alignas(vamp::FloatVectorAlignment) ConfigurationBuffer
        : std::array<float, Configuration::num_scalars_rounded> {};
    template <std::size_t W> using ConfigurationBlock = vamp::FloatVector<W, dimension>;
    inline static thread_local typename Base::ConfigurationArray fixed{};

    static auto expand(const ConfigurationArray &q) {
        auto full = fixed;
        for (std::size_t i = 0; i < dimension; ++i) full[Layout::indices[i]] = q[i];
        return full;
    }
    template <std::size_t W> static auto expand(const ConfigurationBlock<W> &q) {
        typename Base::template ConfigurationBlock<W> full;
        for (std::size_t i = 0; i < Base::dimension; ++i) full[i] = fixed[i];
        for (std::size_t i = 0; i < dimension; ++i) full[Layout::indices[i]] = q[i];
        return full;
    }
    static void scale_configuration(Configuration &q) {
        auto values = q.to_array();
        for (std::size_t i = 0; i < dimension; ++i) {
            const auto j = Layout::indices[i];
            values[i] = values[i] * Base::s_m[j] + Base::s_a[j];
        }
        q = Configuration(values.data());
    }
    static void descale_configuration(Configuration &q) {
        auto values = q.to_array();
        for (std::size_t i = 0; i < dimension; ++i) {
            const auto j = Layout::indices[i];
            values[i] = (values[i] - Base::s_a[j]) * Base::d_m[j];
        }
        q = Configuration(values.data());
    }
    static float space_measure() {
        float measure = 1;
        for (auto i : Layout::indices) measure *= Base::s_m[i];
        return measure;
    }
    template <std::size_t W> static void sphere_fk(
        const ConfigurationBlock<W> &q, typename Base::template Spheres<W> &spheres) {
        Base::template sphere_fk<W>(expand<W>(q), spheres);
    }
    static auto eefk(const ConfigurationArray &q) { return Base::eefk(expand(q)); }
    template <std::size_t W> static bool fkcc(
        const vamp::collision::Environment<vamp::FloatVector<W>> &env,
        const ConfigurationBlock<W> &q) {
        return Base::template fkcc<W>(env, expand<W>(q));
    }
    template <std::size_t W> static bool fkcc_attach(
        const vamp::collision::Environment<vamp::FloatVector<W>> &env,
        const ConfigurationBlock<W> &q) {
        return Base::template fkcc_attach<W>(env, expand<W>(q));
    }
    template <std::size_t W> static auto fkcc_mask(
        const vamp::collision::Environment<vamp::FloatVector<W>> &env,
        const ConfigurationBlock<W> &q) { return Base::template fkcc_mask<W>(env, expand<W>(q)); }
    template <std::size_t W> static auto fkcc_attach_mask(
        const vamp::collision::Environment<vamp::FloatVector<W>> &env,
        const ConfigurationBlock<W> &q) { return Base::template fkcc_attach_mask<W>(env, expand<W>(q)); }
    template <std::size_t W> static void descale_configuration_block(ConfigurationBlock<W> &q) {
        for (std::size_t i=0; i<dimension; ++i) {
            const auto j=Layout::indices[i]; q[i]=(q[i]-Base::s_a[j])*Base::d_m[j];
        }
    }
    template <std::size_t W> static auto fkcc_debug(
        const vamp::collision::Environment<vamp::FloatVector<W>> &env,
        const ConfigurationBlock<W> &q) {
        return Base::template fkcc_debug<W>(env, expand<W>(q));
    }
};
