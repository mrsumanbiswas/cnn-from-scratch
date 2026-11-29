#include "ref.hpp"
#include <cassert>

void linear_forward_ref(const Tensor& x, const Tensor& w, const Tensor& b, Tensor& y) {
    const int N = x.n;
    const int in_features = x.c * x.h * x.w;
    const int out_features = w.n;

    assert(w.c * w.h * w.w == in_features);
    assert(b.numel() == static_cast<size_t>(out_features));
    assert(y.n == N && y.c * y.h * y.w == out_features);

    for (int n = 0; n < N; ++n) {
        const float* x_row = x.ptr() + static_cast<size_t>(n) * in_features;
        float* y_row = y.ptr() + static_cast<size_t>(n) * out_features;

        for (int o = 0; o < out_features; ++o) {
            const float* w_row = w.ptr() + static_cast<size_t>(o) * in_features;
            float sum = b[o];
            for (int i = 0; i < in_features; ++i) {
                sum += x_row[i] * w_row[i];
            }
            y_row[o] = sum;
        }
    }
}

void linear_backward_ref(const Tensor& x, const Tensor& w, const Tensor& dy,
                         Tensor& dx, Tensor& dw, Tensor& db) {
    const int N = x.n;
    const int in_features = x.c * x.h * x.w;
    const int out_features = w.n;

    assert(w.c * w.h * w.w == in_features);
    assert(dy.n == N && dy.c * dy.h * dy.w == out_features);
    assert(dx.numel() == x.numel());
    assert(dw.numel() == w.numel());
    assert(db.numel() == static_cast<size_t>(out_features));

    dx.zero();
    dw.zero();
    db.zero();

    for (int n = 0; n < N; ++n) {
        const float* x_row = x.ptr() + static_cast<size_t>(n) * in_features;
        const float* dy_row = dy.ptr() + static_cast<size_t>(n) * out_features;
        float* dx_row = dx.ptr() + static_cast<size_t>(n) * in_features;

        for (int o = 0; o < out_features; ++o) {
            const float grad_out = dy_row[o];
            const float* w_row = w.ptr() + static_cast<size_t>(o) * in_features;
            float* dw_row = dw.ptr() + static_cast<size_t>(o) * in_features;

            db[o] += grad_out;
            for (int i = 0; i < in_features; ++i) {
                dx_row[i] += grad_out * w_row[i];
                dw_row[i] += grad_out * x_row[i];
            }
        }
    }
}
