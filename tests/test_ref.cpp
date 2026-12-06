#include "ref.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

static void assert_close(const Tensor& actual, const std::vector<float>& expected, float tol = 1e-5f) {
    assert(actual.numel() == expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        float diff = std::fabs(actual[i] - expected[i]);
        if (diff > tol) {
            std::fprintf(stderr, "Mismatch at index %zu: actual=%.6f expected=%.6f (diff=%.3e)\n",
                         i, actual[i], expected[i], diff);
            std::abort();
        }
    }
}

static void test_relu() {
    Tensor x(1, 5);
    x.data = {-2.5f, -0.01f, 0.0f, 0.5f, 3.2f};

    Tensor y(1, 5);
    relu_forward_ref(x, y);
    assert_close(y, {0.0f, 0.0f, 0.0f, 0.5f, 3.2f});

    Tensor dy(1, 5);
    dy.data = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f};

    Tensor dx(1, 5);
    relu_backward_ref(x, dy, dx);
    assert_close(dx, {0.0f, 0.0f, 0.0f, 40.0f, 50.0f});

    std::printf("[test_ref] ReLU forward & backward: PASS\n");
}

static void test_linear() {
    Tensor x(2, 3);
    x.data = {
        1.0f,  2.0f, -1.0f,
        0.5f, -1.0f,  3.0f
    };

    Tensor w(2, 3);
    w.data = {
         2.0f, -1.0f, 0.5f,
        -0.5f,  3.0f, 1.0f
    };

    Tensor b(2);
    b.data = {0.1f, -0.2f};

    Tensor y(2, 2);
    linear_forward_ref(x, w, b, y);
    assert_close(y, {-0.4f, 4.3f, 3.6f, -0.45f});

    Tensor dy(2, 2);
    dy.data = {
        1.0f, -2.0f,
        0.5f,  3.0f
    };

    Tensor dx(2, 3), dw(2, 3), db(2);
    linear_backward_ref(x, w, dy, dx, dw, db);

    assert_close(db, {1.5f, 1.0f});
    assert_close(dw, {1.25f, 1.5f, 0.5f, -0.5f, -7.0f, 11.0f});
    assert_close(dx, {3.0f, -7.0f, -1.5f, -0.5f, 8.5f, 3.25f});

    std::printf("[test_ref] Linear forward & backward: PASS\n");
}

static void test_conv2d_4x4() {
    Tensor x(1, 1, 4, 4);
    x.data = {
        1.0f, 1.0f, 1.0f, 1.0f,
        1.0f, 2.0f, 1.0f, 1.0f,
        1.0f, 1.0f, 3.0f, 1.0f,
        1.0f, 1.0f, 1.0f, 1.0f
    };

    Tensor w(1, 1, 3, 3);
    w.data = {
        1.0f, 1.0f, 1.0f,
        1.0f, 2.0f, 1.0f,
        1.0f, 1.0f, 1.0f
    };

    Tensor b(1);
    b.data = {0.5f};

    Tensor y(1, 1, 4, 4);
    conv2d_forward_ref(x, w, b, y, /*pad=*/1, /*stride=*/1);

    assert_close(y, {
         6.5f,  8.5f,  8.5f,  5.5f,
         8.5f, 14.5f, 13.5f,  9.5f,
         8.5f, 13.5f, 15.5f,  9.5f,
         5.5f,  9.5f,  9.5f,  7.5f
    });

    Tensor dy(1, 1, 4, 4, 1.0f);
    Tensor dx(1, 1, 4, 4), dw(1, 1, 3, 3), db(1);
    conv2d_backward_ref(x, w, dy, dx, dw, db, /*pad=*/1, /*stride=*/1);

    assert_close(db, {16.0f});
    assert_close(dx, {
        5.0f,  7.0f,  7.0f, 5.0f,
        7.0f, 10.0f, 10.0f, 7.0f,
        7.0f, 10.0f, 10.0f, 7.0f,
        5.0f,  7.0f,  7.0f, 5.0f
    });
    assert_close(dw, {
        12.0f, 15.0f, 12.0f,
        15.0f, 19.0f, 15.0f,
        12.0f, 15.0f, 12.0f
    });

    std::printf("[test_ref] Conv2D 4x4 forward & backward: PASS\n");
}

static void test_maxpool2d_4x4() {
    Tensor x(1, 1, 4, 4);
    x.data = {
        1.0f, 5.0f, 4.0f, 2.0f,
        2.0f, 3.0f, 0.0f, 8.0f,
        9.0f, 1.0f, 4.0f, 6.0f,
        3.0f, 2.0f, 7.0f, 5.0f
    };

    Tensor y(1, 1, 2, 2);
    std::vector<int> argmax;
    maxpool2d_forward_ref(x, y, argmax, /*kernel=*/2, /*stride=*/2);

    assert_close(y, {5.0f, 8.0f, 9.0f, 7.0f});
    assert((argmax == std::vector<int>{1, 7, 8, 14}));

    Tensor dy(1, 1, 2, 2);
    dy.data = {10.0f, 20.0f, 30.0f, 40.0f};

    Tensor dx(1, 1, 4, 4);
    maxpool2d_backward_ref(dy, argmax, dx);

    assert_close(dx, {
         0.0f, 10.0f,  0.0f,  0.0f,
         0.0f,  0.0f,  0.0f, 20.0f,
        30.0f,  0.0f,  0.0f,  0.0f,
         0.0f,  0.0f, 40.0f,  0.0f
    });

    std::printf("[test_ref] MaxPool2D 4x4 forward & backward: PASS\n");
}

static void test_softmax_ce() {
    Tensor logits(2, 3);
    logits.data = {
           1.0f,    2.0f,    3.0f,
        1000.0f, 1000.0f, 1000.0f  // tests log-sum-exp overflow protection
    };
    std::vector<int> targets = {2, 0};

    Tensor probs(2, 3);
    const float loss = softmax_ce_forward_ref(logits, targets, probs);
    assert(std::fabs(loss - 0.753109f) < 1e-5f);

    assert_close(probs, {
        0.090031f, 0.244728f, 0.665241f,
        0.333333f, 0.333333f, 0.333333f
    });

    Tensor d_logits(2, 3);
    softmax_ce_backward_ref(probs, targets, d_logits);
    assert_close(d_logits, {
         0.045015f, 0.122364f, -0.167380f,
        -0.333333f, 0.166667f,  0.166667f
    });

    std::printf("[test_ref] Softmax + CrossEntropy forward & backward: PASS\n");
}

int main() {
    test_relu();
    test_linear();
    test_conv2d_4x4();
    test_maxpool2d_4x4();
    test_softmax_ce();
    return 0;
}
