#include <Eigen/Dense>
#include <iostream>
#include "include\neuroforge\layers\dense.hpp"
using namespace std;
int main() {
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
    cout << "Output:\n" << output << "\n";
}