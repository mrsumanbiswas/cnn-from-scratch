#pragma once

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

// Flat NCHW tensor. Templated on element type so the CPU reference can run in
// double for gradient checking while everything else uses float.
template <typename T>
struct BasicTensor {
    int n = 0;
    int c = 0;
    int h = 0;
    int w = 0;
    std::vector<T> data;

    BasicTensor() = default;

    BasicTensor(int n_, int c_, int h_, int w_, T init_val = T(0))
        : n(n_), c(c_), h(h_), w(w_),
          data(static_cast<size_t>(n_) * c_ * h_ * w_, init_val) {}

    BasicTensor(int n_, int features, T init_val = T(0))
        : BasicTensor(n_, features, 1, 1, init_val) {}

    explicit BasicTensor(int length, T init_val = T(0))
        : BasicTensor(1, length, 1, 1, init_val) {}

    size_t numel() const noexcept { return data.size(); }
    size_t bytes() const noexcept { return data.size() * sizeof(T); }
    bool empty() const noexcept { return data.empty(); }

    void fill(T val) { std::fill(data.begin(), data.end(), val); }
    void zero() { fill(T(0)); }

    void reshape(int n_, int c_, int h_, int w_) {
        const size_t expected = static_cast<size_t>(n_) * c_ * h_ * w_;
        if (expected != data.size()) {
            throw std::invalid_argument("Tensor::reshape element count mismatch");
        }
        n = n_;
        c = c_;
        h = h_;
        w = w_;
    }

    constexpr size_t idx(int ni, int ci, int hi, int wi) const noexcept {
        return ((static_cast<size_t>(ni) * c + ci) * h + hi) * w + wi;
    }

    constexpr size_t idx(int ni, int ci) const noexcept {
        return static_cast<size_t>(ni) * c + ci;
    }

    T& at(int ni, int ci, int hi, int wi) {
        assert(ni >= 0 && ni < n && ci >= 0 && ci < c && hi >= 0 && hi < h && wi >= 0 && wi < w);
        return data[idx(ni, ci, hi, wi)];
    }

    const T& at(int ni, int ci, int hi, int wi) const {
        assert(ni >= 0 && ni < n && ci >= 0 && ci < c && hi >= 0 && hi < h && wi >= 0 && wi < w);
        return data[idx(ni, ci, hi, wi)];
    }

    T& at(int ni, int ci) {
        assert(ni >= 0 && ni < n && ci >= 0 && ci < c);
        return data[idx(ni, ci)];
    }

    const T& at(int ni, int ci) const {
        assert(ni >= 0 && ni < n && ci >= 0 && ci < c);
        return data[idx(ni, ci)];
    }

    T& operator[](size_t i) noexcept { return data[i]; }
    const T& operator[](size_t i) const noexcept { return data[i]; }

    T* ptr() noexcept { return data.data(); }
    const T* ptr() const noexcept { return data.data(); }

    static BasicTensor randn(int n_, int c_, int h_, int w_, T mean = T(0), T stddev = T(1), uint32_t seed = 42) {
        BasicTensor t(n_, c_, h_, w_);
        std::mt19937 gen(seed);
        std::normal_distribution<T> dist(mean, stddev);
        for (T& v : t.data) {
            v = dist(gen);
        }
        return t;
    }

    static BasicTensor kaiming_normal(int out_c, int in_c, int kh, int kw, uint32_t seed = 42) {
        const T fan_in = static_cast<T>(in_c * kh * kw);
        const T stddev = std::sqrt(T(2) / fan_in);
        return randn(out_c, in_c, kh, kw, T(0), stddev, seed);
    }
};

using Tensor  = BasicTensor<float>;   // training / GPU-facing
using TensorD = BasicTensor<double>;  // gradcheck only
