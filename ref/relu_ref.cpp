#include "ref.hpp"
#include <cassert>

void relu_forward_ref(const Tensor& x, Tensor& y) {
    assert(x.numel() == y.numel());
    const size_t total = x.numel();
    for (size_t i = 0; i < total; ++i) {
        y[i] = (x[i] > 0.0f) ? x[i] : 0.0f;
    }
}

void relu_backward_ref(const Tensor& x, const Tensor& dy, Tensor& dx) {
    assert(x.numel() == dy.numel());
    assert(x.numel() == dx.numel());
    const size_t total = x.numel();
    for (size_t i = 0; i < total; ++i) {
        dx[i] = (x[i] > 0.0f) ? dy[i] : 0.0f;
    }
}
