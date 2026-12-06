#include "ref.hpp"
#include <cassert>
#include <limits>

template <typename T>
void maxpool2d_forward_ref(const BasicTensor<T>& x, BasicTensor<T>& y, std::vector<int>& argmax,
                           int kernel, int stride) {
    const int N = x.n;
    const int C = x.c;
    const int H = x.h;
    const int W = x.w;

    const int H_out = (H - kernel) / stride + 1;
    const int W_out = (W - kernel) / stride + 1;

    assert(y.n == N && y.c == C && y.h == H_out && y.w == W_out);
    argmax.resize(y.numel());

    for (int n = 0; n < N; ++n) {
        for (int c = 0; c < C; ++c) {
            for (int oh = 0; oh < H_out; ++oh) {
                for (int ow = 0; ow < W_out; ++ow) {
                    T max_val = -std::numeric_limits<T>::infinity();
                    int max_idx = -1;

                    for (int kh = 0; kh < kernel; ++kh) {
                        const int ih = oh * stride + kh;
                        for (int kw = 0; kw < kernel; ++kw) {
                            const int iw = ow * stride + kw;
                            const size_t in_idx = x.idx(n, c, ih, iw);
                            const T val = x[in_idx];
                            if (val > max_val) {
                                max_val = val;
                                max_idx = static_cast<int>(in_idx);
                            }
                        }
                    }

                    const size_t out_idx = y.idx(n, c, oh, ow);
                    y[out_idx] = max_val;
                    argmax[out_idx] = max_idx;
                }
            }
        }
    }
}

template <typename T>
void maxpool2d_backward_ref(const BasicTensor<T>& dy, const std::vector<int>& argmax, BasicTensor<T>& dx) {
    assert(dy.numel() == argmax.size());
    dx.zero();

    const size_t total = dy.numel();
    for (size_t i = 0; i < total; ++i) {
        const int in_idx = argmax[i];
        assert(in_idx >= 0 && static_cast<size_t>(in_idx) < dx.numel());
        dx[static_cast<size_t>(in_idx)] += dy[i];
    }
}

// Explicit instantiations: float (training) and double (gradcheck)
template void maxpool2d_forward_ref<float>(const BasicTensor<float>& x, BasicTensor<float>& y, std::vector<int>& argmax, int kernel, int stride);
template void maxpool2d_forward_ref<double>(const BasicTensor<double>& x, BasicTensor<double>& y, std::vector<int>& argmax, int kernel, int stride);
template void maxpool2d_backward_ref<float>(const BasicTensor<float>& dy, const std::vector<int>& argmax, BasicTensor<float>& dx);
template void maxpool2d_backward_ref<double>(const BasicTensor<double>& dy, const std::vector<int>& argmax, BasicTensor<double>& dx);
