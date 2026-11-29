#pragma once

#include <vector>
#include "tensor.hpp"

// ReLU
void relu_forward_ref(const Tensor& x, Tensor& y);
void relu_backward_ref(const Tensor& x, const Tensor& dy, Tensor& dx);

// Linear (Fully Connected): x (N, in), w (out, in), b (1, out) -> y (N, out)
void linear_forward_ref(const Tensor& x, const Tensor& w, const Tensor& b, Tensor& y);
void linear_backward_ref(const Tensor& x, const Tensor& w, const Tensor& dy,
                         Tensor& dx, Tensor& dw, Tensor& db);

// Conv2D: x (N, C_in, H, W), w (C_out, C_in, K_h, K_w), b (1, C_out) -> y (N, C_out, H_out, W_out)
void conv2d_forward_ref(const Tensor& x, const Tensor& w, const Tensor& b, Tensor& y,
                        int pad = 1, int stride = 1);
void conv2d_backward_ref(const Tensor& x, const Tensor& w, const Tensor& dy,
                         Tensor& dx, Tensor& dw, Tensor& db,
                         int pad = 1, int stride = 1);

// MaxPool2D (2x2, stride 2 default): x (N, C, H, W) -> y (N, C, H/2, W/2), saves flat input argmax
void maxpool2d_forward_ref(const Tensor& x, Tensor& y, std::vector<int>& argmax,
                           int kernel = 2, int stride = 2);
void maxpool2d_backward_ref(const Tensor& dy, const std::vector<int>& argmax, Tensor& dx);

// Softmax + Cross-Entropy Loss: logits (N, C), targets [N] -> returns mean loss, fills probs (N, C)
float softmax_ce_forward_ref(const Tensor& logits, const std::vector<int>& targets, Tensor& probs);
void softmax_ce_backward_ref(const Tensor& probs, const std::vector<int>& targets, Tensor& d_logits);
