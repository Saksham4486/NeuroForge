#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <Eigen/Dense>
#include "neuroforge/activations/ReLU.hpp"
#include "neuroforge/activations/Sigmoid.hpp"
#include "neuroforge/engine/Sequential.hpp"
#include "neuroforge/layers/ActivationLayer.hpp"
#include "neuroforge/layers/Dense.hpp"
// Plain checks instead of assert(), so they still run in Release builds.
static int failures = 0;
static void check(bool ok, const std::string& name) {
    std::cout << (ok ? "PASS  " : "FAIL  ") << name << "\n";
    if (!ok) ++failures;
}
static bool near(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b, double tol = 1e-7) {
    return a.rows() == b.rows() && a.cols() == b.cols() &&
           (a - b).cwiseAbs().maxCoeff() < tol;
}
template <typename Function>
static bool throwsLogicError(Function f) {
    try {
        f();
    } catch (const std::logic_error&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}
// L = sum(output * g), so dL/d(output) = g.
static double objective(Sequential& model, const Eigen::MatrixXd& x, const Eigen::MatrixXd& g) {
    return (model.forward(x).array() * g.array()).sum();
}

static bool inputGradientMatches(Sequential& model, const Eigen::MatrixXd& x,
                                 const Eigen::MatrixXd& g) {
    model.forward(x);
    const Eigen::MatrixXd analytic = model.backward(g);

    const double h = 1e-5;
    Eigen::MatrixXd numeric(x.rows(), x.cols());
    for (Eigen::Index i = 0; i < x.rows(); ++i) {
        for (Eigen::Index j = 0; j < x.cols(); ++j) {
            Eigen::MatrixXd plus = x, minus = x;
            plus(i, j) += h;
            minus(i, j) -= h;
            numeric(i, j) = (objective(model, plus, g) - objective(model, minus, g)) / (2.0 * h);
        }
    }
    return near(analytic, numeric);
}

// Checks the weight and bias gradients of one Dense layer inside the model.
static bool parameterGradientsMatch(Sequential& model, Dense& dense,
                                    const Eigen::MatrixXd& x, const Eigen::MatrixXd& g) {
    model.forward(x);
    model.backward(g);

    const Eigen::MatrixXd weights = dense.weights().value;
    const Eigen::MatrixXd bias = dense.bias().value;
    const Eigen::MatrixXd weightGradient = dense.weights().gradient;
    const Eigen::MatrixXd biasGradient = dense.bias().gradient;

    const double h = 1e-5;
    auto numericAt = [&](bool isWeight, Eigen::Index i, Eigen::Index j) {
        Eigen::MatrixXd w = weights, b = bias;
        Eigen::MatrixXd& target = isWeight ? w : b;
        target(i, j) += h;
        dense.setParameters(w, b);
        const double up = objective(model, x, g);
        target(i, j) -= 2.0 * h;
        dense.setParameters(w, b);
        const double down = objective(model, x, g);
        dense.setParameters(weights, bias);
        return (up - down) / (2.0 * h);
    };

    Eigen::MatrixXd numericWeights(weights.rows(), weights.cols());
    for (Eigen::Index i = 0; i < weights.rows(); ++i)
        for (Eigen::Index j = 0; j < weights.cols(); ++j)
            numericWeights(i, j) = numericAt(true, i, j);

    Eigen::MatrixXd numericBias(bias.rows(), bias.cols());
    for (Eigen::Index j = 0; j < bias.cols(); ++j)
        numericBias(0, j) = numericAt(false, 0, j);

    return near(weightGradient, numericWeights) && near(biasGradient, numericBias);
}

// Hand-picked values, so expected results can be worked out on paper.
static std::unique_ptr<Dense> firstDense() {
    auto dense = std::make_unique<Dense>(2, 2, 1);
    Eigen::MatrixXd w(2, 2), b(1, 2);
    w << 1, -1,
         2, 1;
    b << 0, 1;
    dense->setParameters(w, b);
    return dense;
}

static std::unique_ptr<Dense> secondDense() {
    auto dense = std::make_unique<Dense>(2, 1, 2);
    Eigen::MatrixXd w(2, 1), b(1, 1);
    w << 1, -2;
    b << 0.5;
    dense->setParameters(w, b);
    return dense;
}

static Eigen::MatrixXd sampleInput() {
    Eigen::MatrixXd x(2, 2);
    x << 1, 2,
        -1, -1;
    return x;
}

static void testOneDense() {
    Sequential model;
    auto dense = firstDense();
    Dense* handle = dense.get();
    model.add(std::move(dense));
    check(model.layerCount() == 1, "One Dense: layer count");

    const Eigen::MatrixXd x = sampleInput();
    Eigen::MatrixXd expected(2, 2);
    expected << 5, 2,
               -3, 1;
    check(near(model.forward(x), expected), "One Dense: forward output");

    const Eigen::MatrixXd g = Eigen::MatrixXd::Ones(2, 2);
    Eigen::MatrixXd expectedGradient(2, 2);
    expectedGradient << 0, 3,
                        0, 3;
    check(near(model.backward(g), expectedGradient), "One Dense: input gradient");
    check(parameterGradientsMatch(model, *handle, x, g), "One Dense: parameter gradients");
}

static void testDenseReluDense() {
    Sequential model;
    auto first = firstDense();
    auto second = secondDense();
    Dense* a = first.get();
    Dense* b = second.get();
    model.add(std::move(first));
    model.add(std::make_unique<ActivationLayer>(std::make_unique<ReLU>()));
    model.add(std::move(second));
    check(model.layerCount() == 3, "Dense-ReLU-Dense: layer count");

    const Eigen::MatrixXd x = sampleInput();
    Eigen::MatrixXd expected(2, 1);
    expected << 1.5, -1.5;
    check(near(model.forward(x), expected), "Dense-ReLU-Dense: forward output");

    const Eigen::MatrixXd g = Eigen::MatrixXd::Ones(2, 1);
    Eigen::MatrixXd expectedGradient(2, 2);
    expectedGradient << 3, 0,
                        2, -2;
    check(near(model.backward(g), expectedGradient), "Dense-ReLU-Dense: input gradient");
    check(inputGradientMatches(model, x, g), "Dense-ReLU-Dense: numerical input gradient");
    check(parameterGradientsMatch(model, *a, x, g), "Dense-ReLU-Dense: first Dense gradients");
    check(parameterGradientsMatch(model, *b, x, g), "Dense-ReLU-Dense: second Dense gradients");
}
static void testDenseReluDenseSigmoid() {
    Sequential model;
    auto first = firstDense();
    auto second = secondDense();
    Dense* a = first.get();
    Dense* b = second.get();
    model.add(std::move(first));
    model.add(std::make_unique<ActivationLayer>(std::make_unique<ReLU>()));
    model.add(std::move(second));
    model.add(std::make_unique<ActivationLayer>(std::make_unique<Sigmoid>()));
    check(model.layerCount() == 4, "Dense-ReLU-Dense-Sigmoid: layer count");
    const Eigen::MatrixXd x = sampleInput();
    Eigen::MatrixXd expected(2, 1);
    expected << 1.0 / (1.0 + std::exp(-1.5)),
                1.0 / (1.0 + std::exp(1.5));
    check(near(model.forward(x), expected), "Dense-ReLU-Dense-Sigmoid: forward output");
    const Eigen::MatrixXd g = Eigen::MatrixXd::Ones(2, 1);
    check(inputGradientMatches(model, x, g), "Dense-ReLU-Dense-Sigmoid: numerical input gradient");
    check(parameterGradientsMatch(model, *a, x, g), "Dense-ReLU-Dense-Sigmoid: first Dense gradients");
    check(parameterGradientsMatch(model, *b, x, g), "Dense-ReLU-Dense-Sigmoid: second Dense gradients");
}
static void testEmptyAndOrdering() {
    const Eigen::MatrixXd x = sampleInput();

    Sequential empty;
    check(empty.layerCount() == 0, "Empty model: layer count is 0");
    check(throwsLogicError([&] { empty.forward(x); }), "Empty model: forward throws");
    check(throwsLogicError([&] { empty.backward(x); }), "Empty model: backward throws");
    Sequential model;
    model.add(firstDense());
    check(throwsLogicError([&] { model.backward(x); }), "Backward before forward throws");
}
int main() {
    testOneDense();
    testDenseReluDense();
    testDenseReluDenseSigmoid();
    testEmptyAndOrdering();

    if (failures == 0) {
        std::cout << "\nAll Sequential tests passed\n";
        return 0;
    }
    std::cout << "\n" << failures << " Sequential test(s) failed\n";
    return 1;
}