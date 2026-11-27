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

struct Tensor {
    int n = 0;
    int c = 0;
    int h = 0;
    int w = 0;
    std::vector<float> data;

    Tensor() = default;

    Tensor(int n_, int c_, int h_, int w_, float init_val = 0.0f)
        : n(n_), c(c_), h(h_), w(w_),
          data(static_cast<size_t>(n_) * c_ * h_ * w_, init_val) {}

    Tensor(int n_, int features, float init_val = 0.0f)
        : Tensor(n_, features, 1, 1, init_val) {}

    explicit Tensor(int length, float init_val = 0.0f)
        : Tensor(1, length, 1, 1, init_val) {}

    size_t numel() const noexcept { return data.size(); }
    size_t bytes() const noexcept { return data.size() * sizeof(float); }
    bool empty() const noexcept { return data.empty(); }

    void fill(float val) { std::fill(data.begin(), data.end(), val); }
    void zero() { fill(0.0f); }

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

    float& at(int ni, int ci, int hi, int wi) {
        assert(ni >= 0 && ni < n && ci >= 0 && ci < c && hi >= 0 && hi < h && wi >= 0 && wi < w);
        return data[idx(ni, ci, hi, wi)];
    }

    const float& at(int ni, int ci, int hi, int wi) const {
        assert(ni >= 0 && ni < n && ci >= 0 && ci < c && hi >= 0 && hi < h && wi >= 0 && wi < w);
        return data[idx(ni, ci, hi, wi)];
    }

    float& at(int ni, int ci) {
        assert(ni >= 0 && ni < n && ci >= 0 && ci < c);
        return data[idx(ni, ci)];
    }

    const float& at(int ni, int ci) const {
        assert(ni >= 0 && ni < n && ci >= 0 && ci < c);
        return data[idx(ni, ci)];
    }

    float& operator[](size_t i) noexcept { return data[i]; }
    const float& operator[](size_t i) const noexcept { return data[i]; }

    float* ptr() noexcept { return data.data(); }
    const float* ptr() const noexcept { return data.data(); }

    static Tensor randn(int n_, int c_, int h_, int w_, float mean = 0.0f, float stddev = 1.0f, uint32_t seed = 42) {
        Tensor t(n_, c_, h_, w_);
        std::mt19937 gen(seed);
        std::normal_distribution<float> dist(mean, stddev);
        for (float& v : t.data) {
            v = dist(gen);
        }
        return t;
    }

    static Tensor kaiming_normal(int out_c, int in_c, int kh, int kw, uint32_t seed = 42) {
        const float fan_in = static_cast<float>(in_c * kh * kw);
        const float stddev = std::sqrt(2.0f / fan_in);
        return randn(out_c, in_c, kh, kw, 0.0f, stddev, seed);
    }
};
