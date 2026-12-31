
#include <iostream>
#include <cassert>
#include <Eigen/Dense>
#include "neuroforge/layers/Dense.hpp"

int main() {

    Dense dense(2, 2, 42);

    Eigen::MatrixXd X(2, 2);
    X << 1, 2,
         3, 4;

    Eigen::MatrixXd W(2, 2);
    W << 2, 1,
         1, 3;

    Eigen::MatrixXd b(1, 2);
    b << 1, 2;

    dense.setParameters(W, b);

    // Test forward pass
    Eigen::MatrixXd output = dense.forward(X);

    Eigen::MatrixXd expectedOutput(2, 2);
    expectedOutput << 5, 9,
                      11, 17;

    assert(output.isApprox(expectedOutput));

    std::cout << "Forward pass passed!\n";

    // Upstream gradient
    Eigen::MatrixXd dY(2, 2);
    dY << 1, 2,
          3, 4;

    // Test backward pass
    Eigen::MatrixXd dX = dense.backward(dY);

    Eigen::MatrixXd expectedDW(2, 2);
    expectedDW << 10, 14,
                  14, 20;

    Eigen::MatrixXd expectedDB(1, 2);
    expectedDB << 4, 6;

    Eigen::MatrixXd expectedDX(2, 2);
    expectedDX << 4, 7,
                  10, 15;

    assert(dense.weights().gradient.isApprox(expectedDW));
    assert(dense.bias().gradient.isApprox(expectedDB));
    assert(dX.isApprox(expectedDX));

    std::cout << "Weight gradient passed!\n";
    std::cout << "Bias gradient passed!\n";
    std::cout << "Input gradient passed!\n";

    std::cout << "\nAll Dense tests passed!\n";

    return 0;
}
