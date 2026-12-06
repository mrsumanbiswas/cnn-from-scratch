#pragma once

// Host-callable launchers for the GPU kernels. Every pointer is a DEVICE pointer.
// Each launcher mirrors a function in ref/ (e.g. relu_forward_gpu <-> relu_forward_ref).

// ReLU: y = max(x, 0); dx = (x > 0) ? dy : 0.  n = total number of elements.
void relu_forward_gpu(const float* x, float* y, int n);
void relu_backward_gpu(const float* x, const float* dy, float* dx, int n);

// Linear: x (N, in), w (out, in), b (out) -> y (N, out)
void linear_forward_gpu(const float* x, const float* w, const float* b, float* y,
                        int N, int in_features, int out_features);

// Conv2D (flat NCHW): x (N,Cin,H,W), w (Cout,Cin,Kh,Kw), b (Cout) -> y (N,Cout,Hout,Wout)
// with Hout = (H + 2*pad - Kh)/stride + 1 (same for W).
void conv2d_forward_gpu(const float* x, const float* w, const float* b, float* y,
                        int N, int Cin, int H, int W, int Cout, int Kh, int Kw,
                        int pad, int stride);

// MaxPool2D: x (N,C,H,W) -> y (N,C,Hout,Wout); argmax holds the FLAT index into x of each max.
void maxpool2d_forward_gpu(const float* x, float* y, int* argmax,
                           int N, int C, int H, int W, int kernel, int stride);
