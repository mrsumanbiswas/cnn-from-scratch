#include "ref.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>

float softmax_ce_forward_ref(const Tensor& logits, const std::vector<int>& targets, Tensor& probs) {
    const int N = logits.n;
    const int C = logits.c * logits.h * logits.w;

    assert(targets.size() == static_cast<size_t>(N));
    assert(probs.n == N && probs.c * probs.h * probs.w == C);

    double total_loss = 0.0;

    for (int n = 0; n < N; ++n) {
        const float* row_in = logits.ptr() + static_cast<size_t>(n) * C;
        float* row_out = probs.ptr() + static_cast<size_t>(n) * C;

        float max_val = row_in[0];
        for (int c = 1; c < C; ++c) {
            if (row_in[c] > max_val) max_val = row_in[c];
        }

        float sum_exp = 0.0f;
        for (int c = 0; c < C; ++c) {
            float e = std::exp(row_in[c] - max_val);
            row_out[c] = e;
            sum_exp += e;
        }

        const float inv_sum = 1.0f / sum_exp;
        for (int c = 0; c < C; ++c) {
            row_out[c] *= inv_sum;
        }

        const int target = targets[n];
        assert(target >= 0 && target < C);
        const float p_target = std::max(row_out[target], 1e-12f);
        total_loss -= std::log(static_cast<double>(p_target));
    }

    return static_cast<float>(total_loss / static_cast<double>(N));
}

void softmax_ce_backward_ref(const Tensor& probs, const std::vector<int>& targets, Tensor& d_logits) {
    const int N = probs.n;
    const int C = probs.c * probs.h * probs.w;

    assert(targets.size() == static_cast<size_t>(N));
    assert(d_logits.n == N && d_logits.c * d_logits.h * d_logits.w == C);

    const float inv_n = 1.0f / static_cast<float>(N);

    for (int n = 0; n < N; ++n) {
        const float* p_row = probs.ptr() + static_cast<size_t>(n) * C;
        float* g_row = d_logits.ptr() + static_cast<size_t>(n) * C;
        const int target = targets[n];
        assert(target >= 0 && target < C);

        for (int c = 0; c < C; ++c) {
            float indicator = (c == target) ? 1.0f : 0.0f;
            g_row[c] = (p_row[c] - indicator) * inv_n;
        }
    }
}
