#pragma once

#include <vector>
#include "tensor.hpp"

// All reference layers are templates, explicitly instantiated for float and double
// in ref/*.cpp. float is used for training; double is used by gradcheck.

// ReLU
template <typename T>
void relu_forward_ref(const BasicTensor<T>& x, BasicTensor<T>& y);
template <typename T>
void relu_backward_ref(const BasicTensor<T>& x, const BasicTensor<T>& dy, BasicTensor<T>& dx);

// Linear (Fully Connected): x (N, in), w (out, in), b (1, out) -> y (N, out)
template <typename T>
void linear_forward_ref(const BasicTensor<T>& x, const BasicTensor<T>& w, const BasicTensor<T>& b, BasicTensor<T>& y);
template <typename T>
void linear_backward_ref(const BasicTensor<T>& x, const BasicTensor<T>& w, const BasicTensor<T>& dy,
                         BasicTensor<T>& dx, BasicTensor<T>& dw, BasicTensor<T>& db);

// Conv2D: x (N, C_in, H, W), w (C_out, C_in, K_h, K_w), b (1, C_out) -> y (N, C_out, H_out, W_out)
template <typename T>
void conv2d_forward_ref(const BasicTensor<T>& x, const BasicTensor<T>& w, const BasicTensor<T>& b, BasicTensor<T>& y,
                        int pad = 1, int stride = 1);
template <typename T>
void conv2d_backward_ref(const BasicTensor<T>& x, const BasicTensor<T>& w, const BasicTensor<T>& dy,
                         BasicTensor<T>& dx, BasicTensor<T>& dw, BasicTensor<T>& db,
                         int pad = 1, int stride = 1);

// MaxPool2D (2x2, stride 2 default): x (N, C, H, W) -> y (N, C, H/2, W/2), saves flat input argmax
template <typename T>
void maxpool2d_forward_ref(const BasicTensor<T>& x, BasicTensor<T>& y, std::vector<int>& argmax,
                           int kernel = 2, int stride = 2);
template <typename T>
void maxpool2d_backward_ref(const BasicTensor<T>& dy, const std::vector<int>& argmax, BasicTensor<T>& dx);

// Softmax + Cross-Entropy Loss: logits (N, C), targets [N] -> returns mean loss, fills probs (N, C)
template <typename T>
T softmax_ce_forward_ref(const BasicTensor<T>& logits, const std::vector<int>& targets, BasicTensor<T>& probs);
template <typename T>
void softmax_ce_backward_ref(const BasicTensor<T>& probs, const std::vector<int>& targets, BasicTensor<T>& d_logits);
