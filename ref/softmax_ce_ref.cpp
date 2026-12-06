#include "ref.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>

template <typename T>
T softmax_ce_forward_ref(const BasicTensor<T>& logits, const std::vector<int>& targets, BasicTensor<T>& probs) {
    const int N = logits.n;
    const int C = logits.c * logits.h * logits.w;

    assert(targets.size() == static_cast<size_t>(N));
    assert(probs.n == N && probs.c * probs.h * probs.w == C);

    double total_loss = 0.0;

    for (int n = 0; n < N; ++n) {
        const T* row_in = logits.ptr() + static_cast<size_t>(n) * C;
        T* row_out = probs.ptr() + static_cast<size_t>(n) * C;

        T max_val = row_in[0];
        for (int c = 1; c < C; ++c) {
            if (row_in[c] > max_val) max_val = row_in[c];
        }

        T sum_exp = 0.0f;
        for (int c = 0; c < C; ++c) {
            T e = std::exp(row_in[c] - max_val);
            row_out[c] = e;
            sum_exp += e;
        }

        const T inv_sum = 1.0f / sum_exp;
        for (int c = 0; c < C; ++c) {
            row_out[c] *= inv_sum;
        }

        const int target = targets[n];
        assert(target >= 0 && target < C);
        const T p_target = std::max(row_out[target], static_cast<T>(1e-12));
        total_loss -= std::log(static_cast<double>(p_target));
    }

    return static_cast<T>(total_loss / static_cast<double>(N));
}

template <typename T>
void softmax_ce_backward_ref(const BasicTensor<T>& probs, const std::vector<int>& targets, BasicTensor<T>& d_logits) {
    const int N = probs.n;
    const int C = probs.c * probs.h * probs.w;

    assert(targets.size() == static_cast<size_t>(N));
    assert(d_logits.n == N && d_logits.c * d_logits.h * d_logits.w == C);

    const T inv_n = 1.0f / static_cast<T>(N);

    for (int n = 0; n < N; ++n) {
        const T* p_row = probs.ptr() + static_cast<size_t>(n) * C;
        T* g_row = d_logits.ptr() + static_cast<size_t>(n) * C;
        const int target = targets[n];
        assert(target >= 0 && target < C);

        for (int c = 0; c < C; ++c) {
            T indicator = (c == target) ? 1.0f : 0.0f;
            g_row[c] = (p_row[c] - indicator) * inv_n;
        }
    }
}

// Explicit instantiations: float (training) and double (gradcheck)
template float softmax_ce_forward_ref<float>(const BasicTensor<float>& logits, const std::vector<int>& targets, BasicTensor<float>& probs);
template double softmax_ce_forward_ref<double>(const BasicTensor<double>& logits, const std::vector<int>& targets, BasicTensor<double>& probs);
template void softmax_ce_backward_ref<float>(const BasicTensor<float>& probs, const std::vector<int>& targets, BasicTensor<float>& d_logits);
template void softmax_ce_backward_ref<double>(const BasicTensor<double>& probs, const std::vector<int>& targets, BasicTensor<double>& d_logits);
