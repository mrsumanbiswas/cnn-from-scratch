#include "cuda_utils.cuh"
#include "kernels.cuh"

constexpr int CONV_BLOCK = 256;

// One thread per output element y[n][oc][oh][ow] (flat NCHW:
// idx = ((n*Cout + oc)*Hout + oh)*Wout + ow). Each thread only WRITES its own
// output element, so no two threads touch the same memory and no atomics are needed.
// Loop order (ic, kh, kw) matches ref/conv2d_ref.cpp so float rounding agrees.
__global__ void conv2d_forward_kernel(const float* x, const float* w, const float* b, float* y,
                                      int N, int Cin, int H, int W, int Cout, int Kh, int Kw,
                                      int pad, int stride, int Hout, int Wout) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * Cout * Hout * Wout) return;

    // Undo the flat index into (n, oc, oh, ow)
    const int ow = idx % Wout;
    const int oh = (idx / Wout) % Hout;
    const int oc = (idx / (Wout * Hout)) % Cout;
    const int n = idx / (Wout * Hout * Cout);

    float sum = b[oc];
    for (int ic = 0; ic < Cin; ++ic) {
        for (int kh = 0; kh < Kh; ++kh) {
            const int ih = oh * stride - pad + kh;  // input row this tap reads
            if (ih < 0 || ih >= H) continue;        // zero padding: outside = 0, skip
            for (int kw = 0; kw < Kw; ++kw) {
                const int iw = ow * stride - pad + kw;
                if (iw < 0 || iw >= W) continue;
                // x[n][ic][ih][iw] and w[oc][ic][kh][kw] in flat NCHW
                const float xv = x[((static_cast<size_t>(n) * Cin + ic) * H + ih) * W + iw];
                const float wv = w[((static_cast<size_t>(oc) * Cin + ic) * Kh + kh) * Kw + kw];
                sum += xv * wv;
            }
        }
    }
    y[idx] = sum;
}

void conv2d_forward_gpu(const float* x, const float* w, const float* b, float* y,
                        int N, int Cin, int H, int W, int Cout, int Kh, int Kw,
                        int pad, int stride) {
    const int Hout = (H + 2 * pad - Kh) / stride + 1;
    const int Wout = (W + 2 * pad - Kw) / stride + 1;
    const int total = N * Cout * Hout * Wout;
    if (total <= 0) return;
    const int grid = ceil_div(total, CONV_BLOCK);
    conv2d_forward_kernel<<<grid, CONV_BLOCK>>>(x, w, b, y, N, Cin, H, W, Cout, Kh, Kw, pad,
                                                stride, Hout, Wout);
    CUDA_CHECK_LAST();
}
