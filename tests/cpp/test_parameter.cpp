
#include <iostream>
#include <cassert>
#include <stdexcept>
#include <Eigen/Dense>

// Change this include to your actual Parameter.hpp path
#include "neuroforge/core/parameter.hpp"

void testValidParameter() {
    Parameter p(3, 4);

    assert(p.value.rows() == 3);
    assert(p.value.cols() == 4);

    assert(p.gradient.rows() == 3);
    assert(p.gradient.cols() == 4);

    assert(p.value.isZero());
    assert(p.gradient.isZero());

    std::cout << "Valid parameter test passed\n";
}

void testInvalidDimensions() {
    bool exceptionCaught = false;

    try {
        Parameter p(0, 4);
    }
    catch (const std::invalid_argument&) {
        exceptionCaught = true;
    }

    assert(exceptionCaught);

    exceptionCaught = false;

    try {
        Parameter p(3, -2);
    }
    catch (const std::invalid_argument&) {
        exceptionCaught = true;
    }

    assert(exceptionCaught);

    std::cout << "Invalid dimension tests passed\n";
}

void testInitialMatrix() {
    Eigen::MatrixXd initial(2, 3);
    initial.setOnes();

    Parameter p(initial);

    assert(p.value.rows() == 2);
    assert(p.value.cols() == 3);
    assert(p.value.isOnes());
    assert(p.gradient.isZero());

    std::cout << "Initial matrix test passed\n";
}

void testEmptyInitialMatrix() {
    bool exceptionCaught = false;

    try {
        Eigen::MatrixXd initial(0, 3);
        Parameter p(initial);
    }
    catch (const std::invalid_argument&) {
        exceptionCaught = true;
    }

    assert(exceptionCaught);

    std::cout << "Empty matrix test passed\n";
}

void testZeroGradient() {
    Parameter p(2, 3);

    p.gradient.setOnes();

    assert(p.gradient.isOnes());

    p.zeroGradient();

    assert(p.gradient.isZero());

    std::cout << "Zero gradient test passed\n";
}

int main() {
    testValidParameter();
    testInvalidDimensions();
    testInitialMatrix();
    testEmptyInitialMatrix();
    testZeroGradient();

    std::cout << "\nAll Parameter tests passed!\n";

    return 0;
}
