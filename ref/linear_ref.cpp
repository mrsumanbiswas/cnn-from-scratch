#include "ref.hpp"
#include <cassert>

template <typename T>
void linear_forward_ref(const BasicTensor<T>& x, const BasicTensor<T>& w, const BasicTensor<T>& b, BasicTensor<T>& y) {
    const int N = x.n;
    const int in_features = x.c * x.h * x.w;
    const int out_features = w.n;

    assert(w.c * w.h * w.w == in_features);
    assert(b.numel() == static_cast<size_t>(out_features));
    assert(y.n == N && y.c * y.h * y.w == out_features);

    for (int n = 0; n < N; ++n) {
        const T* x_row = x.ptr() + static_cast<size_t>(n) * in_features;
        T* y_row = y.ptr() + static_cast<size_t>(n) * out_features;

        for (int o = 0; o < out_features; ++o) {
            const T* w_row = w.ptr() + static_cast<size_t>(o) * in_features;
            T sum = b[o];
            for (int i = 0; i < in_features; ++i) {
                sum += x_row[i] * w_row[i];
            }
            y_row[o] = sum;
        }
    }
}

template <typename T>
void linear_backward_ref(const BasicTensor<T>& x, const BasicTensor<T>& w, const BasicTensor<T>& dy,
                         BasicTensor<T>& dx, BasicTensor<T>& dw, BasicTensor<T>& db) {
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
        const T* x_row = x.ptr() + static_cast<size_t>(n) * in_features;
        const T* dy_row = dy.ptr() + static_cast<size_t>(n) * out_features;
        T* dx_row = dx.ptr() + static_cast<size_t>(n) * in_features;

        for (int o = 0; o < out_features; ++o) {
            const T grad_out = dy_row[o];
            const T* w_row = w.ptr() + static_cast<size_t>(o) * in_features;
            T* dw_row = dw.ptr() + static_cast<size_t>(o) * in_features;

            db[o] += grad_out;
            for (int i = 0; i < in_features; ++i) {
                dx_row[i] += grad_out * w_row[i];
                dw_row[i] += grad_out * x_row[i];
            }
        }
    }
}

// Explicit instantiations: float (training) and double (gradcheck)
template void linear_forward_ref<float>(const BasicTensor<float>& x, const BasicTensor<float>& w, const BasicTensor<float>& b, BasicTensor<float>& y);
template void linear_forward_ref<double>(const BasicTensor<double>& x, const BasicTensor<double>& w, const BasicTensor<double>& b, BasicTensor<double>& y);
template void linear_backward_ref<float>(const BasicTensor<float>& x, const BasicTensor<float>& w, const BasicTensor<float>& dy, BasicTensor<float>& dx, BasicTensor<float>& dw, BasicTensor<float>& db);
template void linear_backward_ref<double>(const BasicTensor<double>& x, const BasicTensor<double>& w, const BasicTensor<double>& dy, BasicTensor<double>& dx, BasicTensor<double>& dw, BasicTensor<double>& db);
