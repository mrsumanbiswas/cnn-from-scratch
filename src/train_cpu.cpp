#include "dataset.hpp"
#include "ref.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace {

void sgd_step(Tensor& param, const Tensor& grad, float lr) {
    const size_t n = param.numel();
    for (size_t i = 0; i < n; ++i) {
        param[i] -= lr * grad[i];
    }
}

int count_correct(const Tensor& probs, const std::vector<int>& targets) {
    const int N = probs.n;
    const int C = probs.c;
    int correct = 0;
    for (int n = 0; n < N; ++n) {
        const float* row = probs.ptr() + static_cast<size_t>(n) * C;
        int best_c = 0;
        for (int c = 1; c < C; ++c) {
            if (row[c] > row[best_c]) best_c = c;
        }
        if (best_c == targets[n]) ++correct;
    }
    return correct;
}

struct TinyCNN {
    // Conv1: 1 -> 8, 3x3
    Tensor w1{8, 1, 3, 3}, b1{8};
    Tensor dw1{8, 1, 3, 3}, db1{8};

    // Conv2: 8 -> 16, 3x3
    Tensor w2{16, 8, 3, 3}, b2{16};
    Tensor dw2{16, 8, 3, 3}, db2{16};

    // FC: 16 * 7 * 7 (784) -> 10
    Tensor w3{10, 784}, b3{10};
    Tensor dw3{10, 784}, db3{10};

    TinyCNN() {
        w1 = Tensor::kaiming_normal(8, 1, 3, 3, /*seed=*/101);
        w2 = Tensor::kaiming_normal(16, 8, 3, 3, /*seed=*/202);
        w3 = Tensor::kaiming_normal(10, 784, 1, 1, /*seed=*/303);
    }

    void step(float lr) {
        sgd_step(w1, dw1, lr);
        sgd_step(b1, db1, lr);
        sgd_step(w2, dw2, lr);
        sgd_step(b2, db2, lr);
        sgd_step(w3, dw3, lr);
        sgd_step(b3, db3, lr);
    }
};

}  // namespace

int main() {
    constexpr int TRAIN_SUBSET = 2000;
    constexpr int TEST_SUBSET = 500;
    constexpr int BATCH_SIZE = 32;
    constexpr int EPOCHS = 100;
    constexpr float LR = 0.05f;

    std::printf("Loading MNIST subset (%d train, %d test)...\n", TRAIN_SUBSET, TEST_SUBSET);
    Dataset train_ds = load_mnist_idx("data/mnist/train-images-idx3-ubyte",
                                      "data/mnist/train-labels-idx1-ubyte",
                                      TRAIN_SUBSET);
    Dataset test_ds = load_mnist_idx("data/mnist/t10k-images-idx3-ubyte",
                                     "data/mnist/t10k-labels-idx1-ubyte",
                                     TEST_SUBSET);

    TinyCNN net;
    std::mt19937 rng(42);
    std::vector<int> indices(train_ds.size());
    std::iota(indices.begin(), indices.end(), 0);

    for (int epoch = 1; epoch <= EPOCHS; ++epoch) {
        const auto t0 = std::chrono::steady_clock::now();
        std::shuffle(indices.begin(), indices.end(), rng);

        double epoch_loss = 0.0;
        int epoch_correct = 0;
        int seen = 0;

        for (int offset = 0; offset + BATCH_SIZE <= train_ds.size(); offset += BATCH_SIZE) {
            Tensor x;
            std::vector<int> y;
            extract_batch(train_ds, indices, offset, BATCH_SIZE, x, y);

            // Forward
            Tensor c1(BATCH_SIZE, 8, 28, 28), a1(BATCH_SIZE, 8, 28, 28), p1(BATCH_SIZE, 8, 14, 14);
            std::vector<int> pool1_argmax;
            conv2d_forward_ref(x, net.w1, net.b1, c1);
            relu_forward_ref(c1, a1);
            maxpool2d_forward_ref(a1, p1, pool1_argmax);

            Tensor c2(BATCH_SIZE, 16, 14, 14), a2(BATCH_SIZE, 16, 14, 14), p2(BATCH_SIZE, 16, 7, 7);
            std::vector<int> pool2_argmax;
            conv2d_forward_ref(p1, net.w2, net.b2, c2);
            relu_forward_ref(c2, a2);
            maxpool2d_forward_ref(a2, p2, pool2_argmax);

            p2.reshape(BATCH_SIZE, 784, 1, 1);
            Tensor logits(BATCH_SIZE, 10), probs(BATCH_SIZE, 10);
            linear_forward_ref(p2, net.w3, net.b3, logits);
            const float loss = softmax_ce_forward_ref(logits, y, probs);

            epoch_loss += static_cast<double>(loss) * BATCH_SIZE;
            epoch_correct += count_correct(probs, y);
            seen += BATCH_SIZE;

            // Backward
            Tensor d_logits(BATCH_SIZE, 10);
            softmax_ce_backward_ref(probs, y, d_logits);

            Tensor dp2_flat(BATCH_SIZE, 784);
            linear_backward_ref(p2, net.w3, d_logits, dp2_flat, net.dw3, net.db3);

            dp2_flat.reshape(BATCH_SIZE, 16, 7, 7);
            Tensor da2(BATCH_SIZE, 16, 14, 14), dc2(BATCH_SIZE, 16, 14, 14), dp1(BATCH_SIZE, 8, 14, 14);
            maxpool2d_backward_ref(dp2_flat, pool2_argmax, da2);
            relu_backward_ref(c2, da2, dc2);
            conv2d_backward_ref(p1, net.w2, dc2, dp1, net.dw2, net.db2);

            Tensor da1(BATCH_SIZE, 8, 28, 28), dc1(BATCH_SIZE, 8, 28, 28), dx(BATCH_SIZE, 1, 28, 28);
            maxpool2d_backward_ref(dp1, pool1_argmax, da1);
            relu_backward_ref(c1, da1, dc1);
            conv2d_backward_ref(x, net.w1, dc1, dx, net.dw1, net.db1);

            net.step(LR);
        }

        // Validation pass
        std::vector<int> val_idx(test_ds.size());
        std::iota(val_idx.begin(), val_idx.end(), 0);
        double val_loss = 0.0;
        int val_correct = 0;
        int val_seen = 0;

        for (int offset = 0; offset + BATCH_SIZE <= test_ds.size(); offset += BATCH_SIZE) {
            Tensor x;
            std::vector<int> y;
            extract_batch(test_ds, val_idx, offset, BATCH_SIZE, x, y);

            Tensor c1(BATCH_SIZE, 8, 28, 28), a1(BATCH_SIZE, 8, 28, 28), p1(BATCH_SIZE, 8, 14, 14);
            std::vector<int> idx1;
            conv2d_forward_ref(x, net.w1, net.b1, c1);
            relu_forward_ref(c1, a1);
            maxpool2d_forward_ref(a1, p1, idx1);

            Tensor c2(BATCH_SIZE, 16, 14, 14), a2(BATCH_SIZE, 16, 14, 14), p2(BATCH_SIZE, 16, 7, 7);
            std::vector<int> idx2;
            conv2d_forward_ref(p1, net.w2, net.b2, c2);
            relu_forward_ref(c2, a2);
            maxpool2d_forward_ref(a2, p2, idx2);

            p2.reshape(BATCH_SIZE, 784, 1, 1);
            Tensor logits(BATCH_SIZE, 10), probs(BATCH_SIZE, 10);
            linear_forward_ref(p2, net.w3, net.b3, logits);
            val_loss += static_cast<double>(softmax_ce_forward_ref(logits, y, probs)) * BATCH_SIZE;
            val_correct += count_correct(probs, y);
            val_seen += BATCH_SIZE;
        }

        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        std::printf("Epoch %d/%d [%.2fs] | train_loss=%.4f train_acc=%.1f%% | val_loss=%.4f val_acc=%.1f%%\n",
                    epoch, EPOCHS, sec,
                    epoch_loss / seen, 100.0 * epoch_correct / seen,
                    val_loss / val_seen, 100.0 * val_correct / val_seen);
    }

    return 0;
}
