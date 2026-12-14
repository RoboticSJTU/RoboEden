#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <array>
#include <algorithm>
#include <cmath>
Eigen::Isometry3f to_isometry(const float *buf) {
    auto out=Eigen::Isometry3f::Identity();
    out.translation()=Eigen::Map<const Eigen::Vector3f>(buf);
    out.linear()=Eigen::Map<const Eigen::Matrix3f>(buf+3);
    return out;
}
#include "fr3_eef.inc"
using Task = Eigen::Matrix<double,6,1>;
using Jacobian = Eigen::Matrix<double,6,7>;
Task difference(const Eigen::Matrix4d &target, const Eigen::Matrix4d &actual) {
    const Eigen::AngleAxisd rotation(target.topLeftCorner<3,3>()*actual.topLeftCorner<3,3>().transpose());
    Task error;
    error.head<3>()=target.topRightCorner<3,1>()-actual.topRightCorner<3,1>();
    error.tail<3>()=rotation.angle()*rotation.axis();
    return error;
}
static int local_ik(const double *matrix, float *state, const double *low, const double *high) {
    const Eigen::Map<const Eigen::Matrix<double,4,4,Eigen::RowMajor>> goal(matrix);
    std::array<float,9> q;
    std::copy_n(state,9,q.begin());
    for (int iteration=0; iteration<35; ++iteration) {
        const Eigen::Matrix4d actual=eefk(q).matrix().cast<double>();
        const auto error=difference(goal,actual);
        if (error.head<3>().norm()<.0002 && error.tail<3>().norm()<.002) {
            std::copy(q.begin(),q.end(),state);
            return 1;
        }
        Jacobian jac;
        for (int j=0;j<7;++j) {
            auto probe=q;
            probe[j]+=.0003f;
            jac.col(j)=difference(eefk(probe).matrix().cast<double>(),actual)/.0003;
        }
        Eigen::Matrix<double,6,6> normal=jac*jac.transpose();
        normal.diagonal().array()+=1.e-5;
        const Eigen::Matrix<double,7,1> dq=jac.transpose()*normal.ldlt().solve(error);
        for (int j=0;j<7;++j) q[j]=std::clamp(q[j]+std::clamp(dq[j],-.15,.15),low[j],high[j]);
    }
    return 0;
}

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
namespace nb = nanobind;
using Pose = nb::ndarray<nb::numpy, const double, nb::shape<4,4>, nb::c_contig, nb::device::cpu>;
using State = nb::ndarray<nb::numpy, float, nb::shape<9>, nb::c_contig, nb::device::cpu>;
using Bounds = nb::ndarray<nb::numpy, const double, nb::shape<9>, nb::c_contig, nb::device::cpu>;
void bind_bucket(nb::module_ &m);
void bind_queries(nb::module_ &m);
NB_MODULE(_fr3_drawer, m) {
    bind_bucket(m);
    bind_queries(m);
    m.def("solve", [](Pose pose, State seed, Bounds lower, Bounds upper) {
        return local_ik(pose.data(), seed.data(), lower.data(), upper.data()) != 0;
    }, nb::arg("pose"), nb::arg("seed").noconvert(), nb::arg("lower"), nb::arg("upper"));
}
