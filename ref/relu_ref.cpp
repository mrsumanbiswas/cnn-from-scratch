#include "ref.hpp"
#include <cassert>

template <typename T>
void relu_forward_ref(const BasicTensor<T>& x, BasicTensor<T>& y) {
    assert(x.numel() == y.numel());
    const size_t total = x.numel();
    for (size_t i = 0; i < total; ++i) {
        y[i] = (x[i] > 0.0f) ? x[i] : 0.0f;
    }
}

template <typename T>
void relu_backward_ref(const BasicTensor<T>& x, const BasicTensor<T>& dy, BasicTensor<T>& dx) {
    assert(x.numel() == dy.numel());
    assert(x.numel() == dx.numel());
    const size_t total = x.numel();
    for (size_t i = 0; i < total; ++i) {
        dx[i] = (x[i] > 0.0f) ? dy[i] : 0.0f;
    }
}

// Explicit instantiations: float (training) and double (gradcheck)
template void relu_forward_ref<float>(const BasicTensor<float>& x, BasicTensor<float>& y);
template void relu_forward_ref<double>(const BasicTensor<double>& x, BasicTensor<double>& y);
template void relu_backward_ref<float>(const BasicTensor<float>& x, const BasicTensor<float>& dy, BasicTensor<float>& dx);
template void relu_backward_ref<double>(const BasicTensor<double>& x, const BasicTensor<double>& dy, BasicTensor<double>& dx);
