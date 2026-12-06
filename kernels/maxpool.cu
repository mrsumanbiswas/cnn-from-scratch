#include "cuda_utils.cuh"
#include "kernels.cuh"

#include <cfloat>

constexpr int POOL_BLOCK = 256;

// One thread per output element y[n][c][oh][ow]. Scans its kernel x kernel window,
// keeps the first maximum (strict '>', same as the reference) and records the FLAT
// index of that input element, which the backward pass will use.
__global__ void maxpool2d_forward_kernel(const float* x, float* y, int* argmax,
                                         int N, int C, int H, int W, int kernel, int stride,
                                         int Hout, int Wout) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * Hout * Wout) return;

    const int ow = idx % Wout;
    const int oh = (idx / Wout) % Hout;
    const int c = (idx / (Wout * Hout)) % C;
    const int n = idx / (Wout * Hout * C);

    float best = -FLT_MAX;
    int best_idx = -1;
    for (int kh = 0; kh < kernel; ++kh) {
        const int ih = oh * stride + kh;
        for (int kw = 0; kw < kernel; ++kw) {
            const int iw = ow * stride + kw;
            const int in_idx = ((n * C + c) * H + ih) * W + iw;  // flat NCHW index into x
            const float v = x[in_idx];
            if (v > best) {
                best = v;
                best_idx = in_idx;
            }
        }
    }
    y[idx] = best;
    argmax[idx] = best_idx;
}

void maxpool2d_forward_gpu(const float* x, float* y, int* argmax,
                           int N, int C, int H, int W, int kernel, int stride) {
    const int Hout = (H - kernel) / stride + 1;
    const int Wout = (W - kernel) / stride + 1;
    const int total = N * C * Hout * Wout;
    if (total <= 0) return;
    const int grid = ceil_div(total, POOL_BLOCK);
    maxpool2d_forward_kernel<<<grid, POOL_BLOCK>>>(x, y, argmax, N, C, H, W, kernel, stride, Hout,
                                                   Wout);
    CUDA_CHECK_LAST();
}
