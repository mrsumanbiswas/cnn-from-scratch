#include "cuda_utils.cuh"
#include <cmath>
#include <cstdio>
#include <vector>

__global__ void vec_add_kernel(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

void run_vec_add_sanity_check() {
    constexpr int N = 1 << 20;
    std::vector<float> h_a(N), h_b(N), h_c(N, 0.0f);

    for (int i = 0; i < N; ++i) {
        h_a[i] = static_cast<float>(i) * 0.001f;
        h_b[i] = static_cast<float>(N - i) * 0.002f;
    }

    DeviceBuffer<float> d_a(N), d_b(N), d_c(N);
    d_a.upload(h_a);
    d_b.upload(h_b);

    constexpr int BLOCK = 256;
    const int grid = ceil_div(N, BLOCK);
    vec_add_kernel<<<grid, BLOCK>>>(d_a.data(), d_b.data(), d_c.data(), N);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    d_c.download(h_c);

    float max_err = 0.0f;
    for (int i = 0; i < N; ++i) {
        float ref = h_a[i] + h_b[i];
        float err = std::fabs(h_c[i] - ref);
        if (err > max_err) max_err = err;
    }

    std::printf("[hello.cu] Vector add (N=%d) max_err=%.3e -> %s\n",
                N, max_err, (max_err < 1e-6f ? "PASS" : "FAIL"));
    if (max_err >= 1e-6f) std::exit(EXIT_FAILURE);
}
