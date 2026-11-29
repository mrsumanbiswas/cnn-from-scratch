#pragma once

#include "tensor.hpp"

// ReLU
void relu_forward_ref(const Tensor& x, Tensor& y);
void relu_backward_ref(const Tensor& x, const Tensor& dy, Tensor& dx);

// Linear (Fully Connected): x (N, in), w (out, in), b (1, out) -> y (N, out)
void linear_forward_ref(const Tensor& x, const Tensor& w, const Tensor& b, Tensor& y);
void linear_backward_ref(const Tensor& x, const Tensor& w, const Tensor& dy,
                         Tensor& dx, Tensor& dw, Tensor& db);
