#include "ref.hpp"
#include <cassert>

template <typename T>
void conv2d_forward_ref(const BasicTensor<T>& x, const BasicTensor<T>& w, const BasicTensor<T>& b, BasicTensor<T>& y,
                        int pad, int stride) {
    const int N = x.n;
    const int C_in = x.c;
    const int H = x.h;
    const int W = x.w;

    const int C_out = w.n;
    const int K_h = w.h;
    const int K_w = w.w;

    const int H_out = (H + 2 * pad - K_h) / stride + 1;
    const int W_out = (W + 2 * pad - K_w) / stride + 1;

    assert(w.c == C_in);
    assert(b.numel() == static_cast<size_t>(C_out));
    assert(y.n == N && y.c == C_out && y.h == H_out && y.w == W_out);

    for (int n = 0; n < N; ++n) {
        for (int oc = 0; oc < C_out; ++oc) {
            const T bias_val = b[oc];
            for (int oh = 0; oh < H_out; ++oh) {
                for (int ow = 0; ow < W_out; ++ow) {
                    T sum = bias_val;
                    for (int ic = 0; ic < C_in; ++ic) {
                        for (int kh = 0; kh < K_h; ++kh) {
                            const int ih = oh * stride - pad + kh;
                            if (ih < 0 || ih >= H) continue;
                            for (int kw = 0; kw < K_w; ++kw) {
                                const int iw = ow * stride - pad + kw;
                                if (iw < 0 || iw >= W) continue;
                                sum += x.at(n, ic, ih, iw) * w.at(oc, ic, kh, kw);
                            }
                        }
                    }
                    y.at(n, oc, oh, ow) = sum;
                }
            }
        }
    }
}

template <typename T>
void conv2d_backward_ref(const BasicTensor<T>& x, const BasicTensor<T>& w, const BasicTensor<T>& dy,
                         BasicTensor<T>& dx, BasicTensor<T>& dw, BasicTensor<T>& db,
                         int pad, int stride) {
    const int N = x.n;
    const int C_in = x.c;
    const int H = x.h;
    const int W = x.w;

    const int C_out = w.n;
    const int K_h = w.h;
    const int K_w = w.w;

    const int H_out = dy.h;
    const int W_out = dy.w;

    assert(w.c == C_in);
    assert(dy.n == N && dy.c == C_out);
    assert(dx.numel() == x.numel());
    assert(dw.numel() == w.numel());
    assert(db.numel() == static_cast<size_t>(C_out));

    dx.zero();
    dw.zero();
    db.zero();

    for (int n = 0; n < N; ++n) {
        for (int oc = 0; oc < C_out; ++oc) {
            for (int oh = 0; oh < H_out; ++oh) {
                for (int ow = 0; ow < W_out; ++ow) {
                    const T grad_out = dy.at(n, oc, oh, ow);
                    db[oc] += grad_out;

                    for (int ic = 0; ic < C_in; ++ic) {
                        for (int kh = 0; kh < K_h; ++kh) {
                            const int ih = oh * stride - pad + kh;
                            if (ih < 0 || ih >= H) continue;
                            for (int kw = 0; kw < K_w; ++kw) {
                                const int iw = ow * stride - pad + kw;
                                if (iw < 0 || iw >= W) continue;

                                dw.at(oc, ic, kh, kw) += x.at(n, ic, ih, iw) * grad_out;
                                dx.at(n, ic, ih, iw) += w.at(oc, ic, kh, kw) * grad_out;
                            }
                        }
                    }
                }
            }
        }
    }
}

// Explicit instantiations: float (training) and double (gradcheck)
template void conv2d_forward_ref<float>(const BasicTensor<float>& x, const BasicTensor<float>& w, const BasicTensor<float>& b, BasicTensor<float>& y, int pad, int stride);
template void conv2d_forward_ref<double>(const BasicTensor<double>& x, const BasicTensor<double>& w, const BasicTensor<double>& b, BasicTensor<double>& y, int pad, int stride);
template void conv2d_backward_ref<float>(const BasicTensor<float>& x, const BasicTensor<float>& w, const BasicTensor<float>& dy, BasicTensor<float>& dx, BasicTensor<float>& dw, BasicTensor<float>& db, int pad, int stride);
template void conv2d_backward_ref<double>(const BasicTensor<double>& x, const BasicTensor<double>& w, const BasicTensor<double>& dy, BasicTensor<double>& dx, BasicTensor<double>& dw, BasicTensor<double>& db, int pad, int stride);
