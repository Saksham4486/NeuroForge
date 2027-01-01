
#pragma once

#include "Activation.hpp"
#include <stdexcept>

class Softmax : public Activation {
private:
    Eigen::MatrixXd outputCache_;
    bool hasForwardPass_ = false;
public:
    Eigen::MatrixXd forward(
        const Eigen::MatrixXd& input
    ) override {
        if (input.rows() == 0 || input.cols() == 0) {
            throw std::invalid_argument(
                "Softmax: input cannot be empty"
            );
        }
        Eigen::VectorXd maxValues =
            input.rowwise().maxCoeff();
        Eigen::ArrayXXd probabilities =
            (input.colwise() - maxValues).array().exp();
        Eigen::ArrayXd sums =
            probabilities.rowwise().sum();
        probabilities.colwise() /= sums;
        outputCache_ = probabilities.matrix();
        hasForwardPass_ = true;
        return outputCache_;
    }
    Eigen::MatrixXd backward(
        const Eigen::MatrixXd& outputGradient
    ) override {
        if (!hasForwardPass_) {
            throw std::logic_error(
                "Softmax: forward must be called first"
            );
        }
        if (outputGradient.rows() != outputCache_.rows() ||
            outputGradient.cols() != outputCache_.cols()) {
            throw std::invalid_argument(
                "Softmax: gradient dimensions mismatch"
            );
        }
        Eigen::VectorXd dot =
            (outputGradient.array() *
             outputCache_.array()).rowwise().sum();
        return (
            outputCache_.array() *
            (outputGradient.colwise() - dot).array()
        ).matrix();
    }
};
