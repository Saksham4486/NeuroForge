#pragma once
#include "Activation.hpp"
class Softmax : public Activation {
public:
    Eigen::MatrixXd forward(const Eigen::MatrixXd& input) override {
        if (input.cols() == 0) return input;
        const Eigen::VectorXd m = input.rowwise().maxCoeff();
        Eigen::ArrayXXd p = (input.colwise() - m).array().exp();
        const Eigen::ArrayXd sums = p.rowwise().sum();
        p.colwise() /= sums;
        return p.matrix();
    }
};