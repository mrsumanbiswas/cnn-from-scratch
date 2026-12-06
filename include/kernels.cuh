#pragma once

// Host-callable launchers for the GPU kernels. Every pointer is a DEVICE pointer.
// Each launcher mirrors a function in ref/ (e.g. relu_forward_gpu <-> relu_forward_ref).

// ReLU: y = max(x, 0); dx = (x > 0) ? dy : 0.  n = total number of elements.
void relu_forward_gpu(const float* x, float* y, int n);
void relu_backward_gpu(const float* x, const float* dy, float* dx, int n);
