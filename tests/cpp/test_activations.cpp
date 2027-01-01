#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <Eigen/Dense>

#include "neuroforge/activations/ReLU.hpp"
#include "neuroforge/activations/Sigmoid.hpp"
#include "neuroforge/activations/Softmax.hpp"
#include "neuroforge/activations/Tanh.hpp"

// Plain checks instead of assert(), so they still run in Release builds.
static int failures = 0;

static void check(bool ok, const std::string& name) {
    std::cout << (ok ? "PASS  " : "FAIL  ") << name << "\n";
    if (!ok) ++failures;
}

static bool near(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b, double tol = 1e-9) {
    return a.rows() == b.rows() && a.cols() == b.cols() &&
           (a - b).cwiseAbs().maxCoeff() < tol;
}

template <typename Exception, typename Function>
static bool throws(Function f) {
    try {
        f();
    } catch (const Exception&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

// Compares backward() with central differences of L = sum(forward(x) * g).
static bool gradientMatches(Activation& activation) {
    Eigen::MatrixXd x(2, 3), g(2, 3);
    x << -1.2, 0.4, 2.0,
          0.7, -0.3, 1.5;
    g << 0.5, -1.0, 2.0,
         1.0, 0.3, -0.7;

    activation.forward(x);
    const Eigen::MatrixXd analytic = activation.backward(g);

    const double h = 1e-5;
    double worst = 0.0;
    for (Eigen::Index i = 0; i < x.rows(); ++i) {
        for (Eigen::Index j = 0; j < x.cols(); ++j) {
            Eigen::MatrixXd plus = x, minus = x;
            plus(i, j) += h;
            minus(i, j) -= h;
            const double up = (activation.forward(plus).array() * g.array()).sum();
            const double down = (activation.forward(minus).array() * g.array()).sum();
            const double numeric = (up - down) / (2.0 * h);
            worst = std::max(worst, std::abs(numeric - analytic(i, j)));
        }
    }
    return worst < 1e-7;
}

// Checks shared by all four activations.
template <typename T>
static void commonChecks(const std::string& name) {
    const Eigen::MatrixXd g = Eigen::MatrixXd::Ones(2, 3);

    T fresh;
    check(throws<std::exception>([&] { fresh.backward(g); }),
          name + ": backward before forward throws");

    T used;
    used.forward(Eigen::MatrixXd::Zero(2, 3));
    check(throws<std::invalid_argument>([&] { used.backward(Eigen::MatrixXd::Ones(3, 3)); }),
          name + ": wrong row count throws");
    check(throws<std::invalid_argument>([&] { used.backward(Eigen::MatrixXd::Ones(2, 2)); }),
          name + ": wrong column count throws");

    T checked;
    check(gradientMatches(checked), name + ": matches numerical gradient");
}

static void testReLU() {
    ReLU relu;
    Eigen::MatrixXd x(1, 3), g(1, 3), out(1, 3), grad(1, 3);
    x << -2, 0, 3;
    g << 5, 5, 5;
    out << 0, 0, 3;
    grad << 0, 0, 5;
    check(near(relu.forward(x), out), "ReLU: forward values");
    check(near(relu.backward(g), grad), "ReLU: backward values, 0 at x = 0");
    commonChecks<ReLU>("ReLU");
}

static void testSigmoid() {
    Sigmoid sigmoid;
    const Eigen::MatrixXd x = Eigen::MatrixXd::Zero(1, 2);
    const Eigen::MatrixXd g = Eigen::MatrixXd::Ones(1, 2);
    check(near(sigmoid.forward(x), Eigen::MatrixXd::Constant(1, 2, 0.5)),
          "Sigmoid: forward at 0");
    check(near(sigmoid.backward(g), Eigen::MatrixXd::Constant(1, 2, 0.25)),
          "Sigmoid: backward at 0");
    commonChecks<Sigmoid>("Sigmoid");
}

static void testTanh() {
    Tanh tanhFn;
    const Eigen::MatrixXd x = Eigen::MatrixXd::Zero(1, 2);
    const Eigen::MatrixXd g = Eigen::MatrixXd::Constant(1, 2, 3.0);
    check(near(tanhFn.forward(x), x), "Tanh: forward at 0");
    check(near(tanhFn.backward(g), g), "Tanh: backward at 0");
    commonChecks<Tanh>("Tanh");
}

static void testSoftmax() {
    Softmax softmax;
    const Eigen::MatrixXd x = Eigen::MatrixXd::Constant(2, 3, 1000.0);
    check(near(softmax.forward(x), Eigen::MatrixXd::Constant(2, 3, 1.0 / 3.0)),
          "Softmax: large equal inputs give 1/3");
    check(near(softmax.backward(Eigen::MatrixXd::Ones(2, 3)), Eigen::MatrixXd::Zero(2, 3)),
          "Softmax: constant upstream gradient gives 0");
    check(throws<std::invalid_argument>([&] { softmax.forward(Eigen::MatrixXd(0, 3)); }),
          "Softmax: empty input throws");
    commonChecks<Softmax>("Softmax");
}

int main() {
    testReLU();
    testSigmoid();
    testTanh();
    testSoftmax();

    if (failures == 0) {
        std::cout << "\nAll activation tests passed\n";
        return 0;
    }
    std::cout << "\n" << failures << " activation test(s) failed\n";
    return 1;
}