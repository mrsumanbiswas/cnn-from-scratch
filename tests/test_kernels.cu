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

DeviceBuffer<float> to_device(const Tensor& t) {
    DeviceBuffer<float> d(t.numel());
    d.upload(t.data);
    return d;
}

void expect_equal_int(const std::string& name, const std::vector<int>& gpu,
                      const std::vector<int>& ref) {
    size_t bad = 0, first_bad = 0;
    if (gpu.size() != ref.size()) bad = 1;
    for (size_t i = 0; bad == 0 && i < gpu.size(); ++i) {
        if (gpu[i] != ref[i]) {
            bad = 1;
            first_bad = i;
        }
    }
    if (bad) {
        std::printf("[test_kernels] %-28s FAIL (first mismatch @ %zu)\n", name.c_str(), first_bad);
    } else {
        std::printf("[test_kernels] %-28s exact match -> PASS\n", name.c_str());
    }
    if (bad) ++g_failures;
}

void test_linear(int N, int in_f, int out_f, std::mt19937& rng) {
    Tensor x(N, in_f), w(out_f, in_f), b(out_f), y_ref(N, out_f);
    fill_uniform(x, rng);
    fill_uniform(w, rng, -0.5f, 0.5f);
    fill_uniform(b, rng);
    linear_forward_ref(x, w, b, y_ref);

    DeviceBuffer<float> d_x = to_device(x), d_w = to_device(w), d_b = to_device(b);
    DeviceBuffer<float> d_y(y_ref.numel());
    linear_forward_gpu(d_x.data(), d_w.data(), d_b.data(), d_y.data(), N, in_f, out_f);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> y_gpu;
    d_y.download(y_gpu);
    expect_close("linear.forward (" + std::to_string(N) + "x" + std::to_string(in_f) + "->" +
                     std::to_string(out_f) + ")",
                 y_gpu, y_ref);
}

void test_conv2d(int N, int Cin, int H, int W, int Cout, int K, int pad, int stride,
                 std::mt19937& rng) {
    const int Hout = (H + 2 * pad - K) / stride + 1;
    const int Wout = (W + 2 * pad - K) / stride + 1;
    Tensor x(N, Cin, H, W), w(Cout, Cin, K, K), b(Cout), y_ref(N, Cout, Hout, Wout);
    fill_uniform(x, rng);
    fill_uniform(w, rng, -0.5f, 0.5f);
    fill_uniform(b, rng);
    conv2d_forward_ref(x, w, b, y_ref, pad, stride);

    DeviceBuffer<float> d_x = to_device(x), d_w = to_device(w), d_b = to_device(b);
    DeviceBuffer<float> d_y(y_ref.numel());
    conv2d_forward_gpu(d_x.data(), d_w.data(), d_b.data(), d_y.data(), N, Cin, H, W, Cout, K, K,
                       pad, stride);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> y_gpu;
    d_y.download(y_gpu);
    expect_close("conv2d.forward (N" + std::to_string(N) + " " + std::to_string(Cin) + "->" +
                     std::to_string(Cout) + " " + std::to_string(H) + "x" + std::to_string(W) +
                     " s" + std::to_string(stride) + ")",
                 y_gpu, y_ref);
}

void test_maxpool2d(int N, int C, int H, int W, std::mt19937& rng) {
    constexpr int K = 2, S = 2;
    const int Hout = (H - K) / S + 1;
    const int Wout = (W - K) / S + 1;
    Tensor x(N, C, H, W), y_ref(N, C, Hout, Wout);
    fill_uniform(x, rng);
    std::vector<int> argmax_ref;
    maxpool2d_forward_ref(x, y_ref, argmax_ref, K, S);

    DeviceBuffer<float> d_x = to_device(x), d_y(y_ref.numel());
    DeviceBuffer<int> d_arg(y_ref.numel());
    maxpool2d_forward_gpu(d_x.data(), d_y.data(), d_arg.data(), N, C, H, W, K, S);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> y_gpu;
    std::vector<int> arg_gpu;
    d_y.download(y_gpu);
    d_arg.download(arg_gpu);
    const std::string tag = " (N" + std::to_string(N) + " C" + std::to_string(C) + " " +
                            std::to_string(H) + "x" + std::to_string(W) + ")";
    expect_close("maxpool.forward" + tag, y_gpu, y_ref);
    expect_equal_int("maxpool.argmax" + tag, arg_gpu, argmax_ref);
}

}  // namespace

int main() {
    run_vec_add_sanity_check();

    std::mt19937 rng(1234);
    // Tiny, not a multiple of the block size, exactly one block, and a large odd size.
    for (int n : {1, 7, 256, 1000003}) test_relu(n, rng);

    test_linear(2, 5, 3, rng);       // tiny
    test_linear(64, 784, 10, rng);   // MNIST head

    test_conv2d(1, 1, 4, 4, 1, 3, 1, 1, rng);      // the 4x4 case from test_ref
    test_conv2d(2, 3, 17, 13, 5, 3, 1, 1, rng);    // odd, non-square sizes
    test_conv2d(2, 3, 17, 17, 4, 3, 1, 2, rng);    // stride 2
    test_conv2d(4, 16, 32, 32, 32, 3, 1, 1, rng);  // bigger

    test_maxpool2d(1, 1, 4, 4, rng);
    test_maxpool2d(2, 3, 6, 10, rng);
    test_maxpool2d(4, 8, 32, 32, rng);

    if (g_failures > 0) {
        std::printf("[test_kernels] %d FAILED\n", g_failures);
        return 1;
    }
    std::printf("[test_kernels] all passed\n");
    return 0;
}
