#include "ref.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

static double dot_double(const TensorD& a, const TensorD& b) {
    double acc = 0.0;
    const size_t n = a.numel();
    for (size_t i = 0; i < n; ++i) {
        acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return acc;
}

static void fill_uniform(TensorD& t, std::mt19937& rng, double low = -1.0, double high = 1.0) {
    std::uniform_real_distribution<double> dist(low, high);
    for (size_t i = 0; i < t.numel(); ++i) {
        t[i] = dist(rng);
    }
}

static void check_param_gradient(const std::string& label,
                                 TensorD& param,
                                 const TensorD& analytic_grad,
                                 const std::function<double()>& loss_fn,
                                 double eps = 1e-3,
                                 double tol = 1e-3) {
    double max_rel_err = 0.0;
    size_t worst_idx = 0;
    double worst_ana = 0.0;
    double worst_num = 0.0;

    const size_t total = param.numel();
    for (size_t i = 0; i < total; ++i) {
        const double orig = param[i];

        param[i] = orig + eps;
        const double l_plus = loss_fn();

        param[i] = orig - eps;
        const double l_minus = loss_fn();

        param[i] = orig;

        const double num_grad = (l_plus - l_minus) / (2.0 * static_cast<double>(eps));
        const double ana_grad = static_cast<double>(analytic_grad[i]);
        const double denom = std::max(std::fabs(ana_grad) + std::fabs(num_grad), 1e-8);
        const double rel_err = std::fabs(ana_grad - num_grad) / denom;

        if (rel_err > max_rel_err) {
            max_rel_err = rel_err;
            worst_idx = i;
            worst_ana = ana_grad;
            worst_num = num_grad;
        }
    }

    const bool pass = (max_rel_err < tol) && std::isfinite(max_rel_err);
    std::printf("[gradcheck] %-24s max_rel_err=%.3e (ana=%.6f, num=%.6f @ %zu) -> %s\n",
                label.c_str(), max_rel_err, worst_ana, worst_num, worst_idx,
                pass ? "PASS" : "FAIL");

    if (!pass) {
        std::exit(EXIT_FAILURE);
    }
}

static void check_relu(std::mt19937& rng) {
    TensorD x(2, 3, 4, 4);
    fill_uniform(x, rng, -1.0, 1.0);
    // Keep away from 0.0 kink so central finite difference doesn't straddle x = 0
    for (size_t i = 0; i < x.numel(); ++i) {
        if (std::fabs(x[i]) < 0.05) x[i] = (x[i] >= 0.0) ? 0.1 : -0.1;
    }

    TensorD y(2, 3, 4, 4);
    TensorD dy(2, 3, 4, 4);
    fill_uniform(dy, rng, -1.0, 1.0);

    TensorD dx(2, 3, 4, 4);
    relu_forward_ref(x, y);
    relu_backward_ref(x, dy, dx);

    auto loss_fn = [&]() -> double {
        relu_forward_ref(x, y);
        return dot_double(y, dy);
    };

    check_param_gradient("ReLU.dx", x, dx, loss_fn);
}

static void check_linear(std::mt19937& rng) {
    TensorD x(3, 7);
    TensorD w(5, 7);
    TensorD b(5);
    fill_uniform(x, rng, -1.0, 1.0);
    fill_uniform(w, rng, -0.8, 0.8);
    fill_uniform(b, rng, -0.5, 0.5);

    TensorD y(3, 5);
    TensorD dy(3, 5);
    fill_uniform(dy, rng, -1.0, 1.0);

    TensorD dx(3, 7), dw(5, 7), db(5);
    linear_forward_ref(x, w, b, y);
    linear_backward_ref(x, w, dy, dx, dw, db);

    auto loss_fn = [&]() -> double {
        linear_forward_ref(x, w, b, y);
        return dot_double(y, dy);
    };

    check_param_gradient("Linear.dx", x, dx, loss_fn);
    check_param_gradient("Linear.dw", w, dw, loss_fn);
    check_param_gradient("Linear.db", b, db, loss_fn);
}

static void check_conv2d(std::mt19937& rng) {
    TensorD x(2, 2, 5, 5);
    TensorD w(3, 2, 3, 3);
    TensorD b(3);
    fill_uniform(x, rng, -1.0, 1.0);
    fill_uniform(w, rng, -0.6, 0.6);
    fill_uniform(b, rng, -0.5, 0.5);

    TensorD y(2, 3, 5, 5);
    TensorD dy(2, 3, 5, 5);
    fill_uniform(dy, rng, -1.0, 1.0);

    TensorD dx(2, 2, 5, 5), dw(3, 2, 3, 3), db(3);
    conv2d_forward_ref(x, w, b, y, /*pad=*/1, /*stride=*/1);
    conv2d_backward_ref(x, w, dy, dx, dw, db, /*pad=*/1, /*stride=*/1);

    auto loss_fn = [&]() -> double {
        conv2d_forward_ref(x, w, b, y, /*pad=*/1, /*stride=*/1);
        return dot_double(y, dy);
    };

    check_param_gradient("Conv2D.dx", x, dx, loss_fn);
    check_param_gradient("Conv2D.dw", w, dw, loss_fn);
    check_param_gradient("Conv2D.db", b, db, loss_fn);
}

static void check_maxpool2d(std::mt19937& rng) {
    TensorD x(2, 2, 4, 4);
    // Ensure distinct values inside every window so +/- eps cannot switch argmax
    for (size_t i = 0; i < x.numel(); ++i) {
        x[i] = -1.5 + 0.05 * static_cast<double>((i * 7) % 64);
    }

    TensorD y(2, 2, 2, 2);
    TensorD dy(2, 2, 2, 2);
    fill_uniform(dy, rng, -1.0, 1.0);

    std::vector<int> argmax;
    TensorD dx(2, 2, 4, 4);
    maxpool2d_forward_ref(x, y, argmax, /*kernel=*/2, /*stride=*/2);
    maxpool2d_backward_ref(dy, argmax, dx);

    auto loss_fn = [&]() -> double {
        std::vector<int> tmp_argmax;
        maxpool2d_forward_ref(x, y, tmp_argmax, /*kernel=*/2, /*stride=*/2);
        return dot_double(y, dy);
    };

    check_param_gradient("MaxPool2D.dx", x, dx, loss_fn);
}

static void check_softmax_ce(std::mt19937& rng) {
    TensorD logits(4, 6);
    fill_uniform(logits, rng, -2.0, 2.0);
    std::vector<int> targets = {0, 3, 5, 2};

    TensorD probs(4, 6);
    TensorD d_logits(4, 6);
    softmax_ce_forward_ref(logits, targets, probs);
    softmax_ce_backward_ref(probs, targets, d_logits);

    auto loss_fn = [&]() -> double {
        TensorD tmp_probs(4, 6);
        return static_cast<double>(softmax_ce_forward_ref(logits, targets, tmp_probs));
    };

    check_param_gradient("SoftmaxCE.d_logits", logits, d_logits, loss_fn);
}

int main() {
    std::mt19937 rng(42);
    check_relu(rng);
    check_linear(rng);
    check_conv2d(rng);
    check_maxpool2d(rng);
    check_softmax_ce(rng);
    std::printf("[gradcheck] All reference layers passed finite-difference check in double (< 1e-3)!\n");
    return 0;
}
