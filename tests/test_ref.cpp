#include "ref.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

static void assert_close(const Tensor& actual, const std::vector<float>& expected, float tol = 1e-6f) {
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

int main() {
    test_relu();
    test_linear();
    return 0;
}
