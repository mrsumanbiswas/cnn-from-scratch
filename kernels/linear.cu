#include "cuda_utils.cuh"
#include "kernels.cuh"

constexpr int LINEAR_BLOCK = 256;

// One thread per output element y[n][o]. The N*out outputs are laid out flat as
// idx = n*out + o, so we recover (n, o) with a divide and a modulo.
__global__ void linear_forward_kernel(const float* x, const float* w, const float* b, float* y,
                                      int N, int in_features, int out_features) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * out_features) return;

    const int n = idx / out_features;
    const int o = idx % out_features;

    const float* x_row = x + static_cast<size_t>(n) * in_features;  // row n of x
    const float* w_row = w + static_cast<size_t>(o) * in_features;  // row o of w

    float sum = b[o];
    for (int i = 0; i < in_features; ++i) {
        sum += x_row[i] * w_row[i];
    }
    y[idx] = sum;
}

void linear_forward_gpu(const float* x, const float* w, const float* b, float* y,
                        int N, int in_features, int out_features) {
    const int total = N * out_features;
    if (total <= 0) return;
    const int grid = ceil_div(total, LINEAR_BLOCK);
    linear_forward_kernel<<<grid, LINEAR_BLOCK>>>(x, w, b, y, N, in_features, out_features);
    CUDA_CHECK_LAST();
}
