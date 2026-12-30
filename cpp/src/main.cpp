#include <Eigen/Dense>
#include <cmath>
#include <iostream>

#include "neuroforge/layers/Dense.hpp"
#include "neuroforge/activations/ReLU.hpp"
#include "neuroforge/activations/Sigmoid.hpp"
#include "neuroforge/activations/Softmax.hpp"
#include "neuroforge/activations/Tanh.hpp"

static bool report(const char* name, const Eigen::MatrixXd& input,
                   const Eigen::MatrixXd& output, bool ok) {
    std::cout << name << "\ninput:\n" << input << "\noutput:\n" << output
              << "\n" << (ok ? "PASS" : "FAIL") << "\n\n";
    return ok;
}

int main() {
    using std::cout;

    Eigen::MatrixXd input(2, 3);
    input << 1.0, 2.0, 3.0,
             4.0, 5.0, 6.0;
    Dense layer(3, 4, 42);
    Eigen::MatrixXd output = layer.forward(input);
    const Eigen::MatrixXd& weights = layer.weights().value;
    const Eigen::MatrixXd& biases = layer.bias().value;
    cout << "Input shape:  " << input.rows() << " x " << input.cols() << "\n";
    cout << "Weight shape: " << weights.rows() << " x " << weights.cols() << "\n";
    cout << "Bias shape:   " << biases.rows() << " x " << biases.cols() << "\n";
    cout << "Output shape: " << output.rows() << " x " << output.cols() << "\n\n";
    cout << "Input:\n" << input << "\n\n";
    cout << "Weights:\n" << weights << "\n\n";
    cout << "Biases:\n" << biases << "\n\n";
    cout << "Output:\n" << output << "\n\n";

    ReLU relu;
    Sigmoid sigmoid;
    Tanh tanhFn;
    Softmax softmax;
    bool all = true;

    cout << "ReLU(Dense):\n" << relu.forward(output) << "\n\n";
    cout << "Sigmoid(Dense):\n" << sigmoid.forward(output) << "\n\n";
    cout << "Tanh(Dense):\n" << tanhFn.forward(output) << "\n\n";
    const Eigen::MatrixXd probabilities = softmax.forward(output);
    cout << "Softmax(Dense):\n" << probabilities << "\n";
    cout << "Row sums: " << probabilities.rowwise().sum().transpose() << "\n\n";

    Eigen::MatrixXd a(2, 3), expected(2, 3);
    a << -2, 0, 3, 4, -5, 6;
    expected << 0, 0, 3, 4, 0, 6;
    const Eigen::MatrixXd r = relu.forward(a);
    all &= report("ReLU", a, r, r.isApprox(expected));

    Eigen::MatrixXd b(1, 3);
    b << -2, 0, 2;

    const Eigen::MatrixXd s = sigmoid.forward(b);
    all &= report("Sigmoid", b, s,
                  (s.array() > 0).all() && (s.array() < 1).all() &&
                      std::abs(s(0, 1) - 0.5) < 1e-12);

    const Eigen::MatrixXd t = tanhFn.forward(b);
    all &= report("Tanh", b, t,
                  (t.array().abs() < 1).all() && std::abs(t(0, 1)) < 1e-12);

    Eigen::MatrixXd c(2, 3);
    c << 1, 2, 3, 2, 4, 6;
    const Eigen::MatrixXd p = softmax.forward(c);
    all &= report("Softmax", c, p,
                  ((p.rowwise().sum().array() - 1.0).abs() < 1e-12).all());

    std::cout << (all ? "All tests passed" : "Some tests failed") << "\n";
    return all ? 0 : 1;
}