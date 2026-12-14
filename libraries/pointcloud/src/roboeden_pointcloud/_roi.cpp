// Fused reprojection of a valid-depth mask into a calibrated hint camera.
// Caller supplies aligned C-order arrays and a zero-initialized output.
#include <atomic>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

extern "C" int roi_project_v1(int height, int width, const float* depth,
                              const uint8_t* mask, const double* params,
                              uint8_t* out, int workers) noexcept {
    const double *inv = params, *src = inv + 9, *dst = src + 16;
    const double *k = dst + 16, *box = k + 9;
    const double offset = box[4], error = box[5], focal = box[6];
    std::atomic<bool> uncertain{false};
    auto rows = [&](int id) {
        for (int y = id * height / workers; y < (id + 1) * height / workers; ++y) {
            if (uncertain.load(std::memory_order_relaxed)) return;
            for (int x = 0; x < width; ++x) {
                const int i = y * width + x;
                const double z = depth[i];
                if (!mask[i] || !(z > 0 && std::isfinite(z))) continue;
                double v[3], delta[3], p[3];
                for (int j = 0; j < 3; ++j) {
                    const double* a = inv + 3*j;
                    v[j] = ((x+offset)*a[0] + (y+offset)*a[1] + a[2])*z;
                }
                for (int j = 0; j < 3; ++j) {
                    const double* a = src + 4*j;
                    delta[j] = (a[0]*v[0] + a[1]*v[1] + a[2]*v[2] + a[3]) - dst[4*j+3];
                }
                for (int j = 0; j < 3; ++j)
                    p[j] = dst[j]*delta[0] + dst[j+4]*delta[1] + dst[j+8]*delta[2];

                // Avoid relying on an identical BLAS reduction order at a decision boundary.
                const double tol = error * (1+z);
                if (p[2] < -tol) continue;
                if (p[2] <= tol) { uncertain = true; return; }
                const double u = k[0]*p[0] + k[1]*p[1] + k[2]*p[2];
                const double w = k[3]*p[0] + k[4]*p[1] + k[5]*p[2];
                const double a = u - box[0]*p[2], b = w - box[1]*p[2];
                const double c = u - box[2]*p[2], d = w - box[3]*p[2];
                const double margin = tol * focal;
                if (std::abs(a) <= margin || std::abs(b) <= margin ||
                    std::abs(c) <= margin || std::abs(d) <= margin) {
                    uncertain = true;
                    return;
                }
                out[i] = a >= 0 && b >= 0 && c <= 0 && d <= 0;
            }
        }
    };
    try {
        std::vector<std::jthread> pool;
        for (int i = 1; i < workers; ++i) pool.emplace_back(rows, i);
        rows(0);
    } catch (...) {
        return -1;
    }
    return uncertain.load() ? 1 : 0;
}
