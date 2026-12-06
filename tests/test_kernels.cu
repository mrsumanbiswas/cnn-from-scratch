// GPU-vs-reference test harness. The CPU reference in ref/ is the source of truth:
// every kernel must match it within TOL. If a test fails, fix the kernel, don't loosen TOL.
#include "cuda_utils.cuh"
#include "kernels.cuh"
#include "ref.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

void run_vec_add_sanity_check();

namespace {

constexpr double TOL = 1e-4;
int g_failures = 0;

void fill_uniform(Tensor& t, std::mt19937& rng, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (size_t i = 0; i < t.numel(); ++i) t[i] = dist(rng);
}

// Compares a downloaded GPU result with the reference tensor; prints one PASS/FAIL line.
void expect_close(const std::string& name, const std::vector<float>& gpu, const Tensor& ref) {
    double max_diff = 0.0;
    size_t worst = 0;
    bool ok = (gpu.size() == ref.numel());
    if (ok) {
        for (size_t i = 0; i < gpu.size(); ++i) {
            const double d = std::fabs(static_cast<double>(gpu[i]) - static_cast<double>(ref[i]));
            if (!std::isfinite(d)) {  // NaN/Inf from the kernel: always a failure
                max_diff = d;
                worst = i;
                ok = false;
                break;
            }
            if (d > max_diff) {
                max_diff = d;
                worst = i;
            }
        }
        if (ok) ok = (max_diff <= TOL);
    }
    std::printf("[test_kernels] %-28s max_abs_diff=%.3e (@ %zu) -> %s\n", name.c_str(), max_diff,
                worst, ok ? "PASS" : "FAIL");
    if (!ok) ++g_failures;
}

void test_relu(int n, std::mt19937& rng) {
    Tensor x(n, 1), dy(n, 1), y_ref(n, 1), dx_ref(n, 1);
    fill_uniform(x, rng);
    fill_uniform(dy, rng);
    x[0] = 0.0f;  // exactly-zero input: both sides must treat it as "not > 0"
    relu_forward_ref(x, y_ref);
    relu_backward_ref(x, dy, dx_ref);

    DeviceBuffer<float> d_x(n), d_dy(n), d_y(n), d_dx(n);
    d_x.upload(x.data);
    d_dy.upload(dy.data);

    relu_forward_gpu(d_x.data(), d_y.data(), n);
    relu_backward_gpu(d_x.data(), d_dy.data(), d_dx.data(), n);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> y_gpu, dx_gpu;
    d_y.download(y_gpu);
    d_dx.download(dx_gpu);

    const std::string suffix = " (n=" + std::to_string(n) + ")";
    expect_close("relu.forward" + suffix, y_gpu, y_ref);
    expect_close("relu.backward" + suffix, dx_gpu, dx_ref);
}

}  // namespace

int main() {
    run_vec_add_sanity_check();

    std::mt19937 rng(1234);
    // Tiny, not a multiple of the block size, exactly one block, and a large odd size.
    for (int n : {1, 7, 256, 1000003}) test_relu(n, rng);

    if (g_failures > 0) {
        std::printf("[test_kernels] %d FAILED\n", g_failures);
        return 1;
    }
    std::printf("[test_kernels] all passed\n");
    return 0;
}
