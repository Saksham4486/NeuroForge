
#pragma once

#include "Activation.hpp"
#include <stdexcept>

class Tanh : public Activation {
private:
    Eigen::MatrixXd outputCache_;
    bool hasForwardPass_ = false;

public:
    Eigen::MatrixXd forward(
        const Eigen::MatrixXd& input
    ) override {
        outputCache_ = input.array().tanh().matrix();
        hasForwardPass_ = true;

        return outputCache_;
    }

    Eigen::MatrixXd backward(
        const Eigen::MatrixXd& outputGradient
    ) override {
        if (!hasForwardPass_) {
            throw std::logic_error(
                "Tanh: forward must be called first"
            );
        }

        if (outputGradient.rows() != outputCache_.rows() ||
            outputGradient.cols() != outputCache_.cols()) {
            throw std::invalid_argument(
                "Tanh: gradient dimensions mismatch"
            );
        }

        return (
            outputGradient.array() *
            (1.0 - outputCache_.array().square())
        ).matrix();
    }
};
