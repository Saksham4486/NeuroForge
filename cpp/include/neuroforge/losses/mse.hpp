#pragma once

#include <stdexcept>
#include <Eigen/Dense>
#include "neuroforge/losses/Loss.hpp"
class MSE : public Loss {
private:
    void validateInputs(const Eigen::MatrixXd& predictions,const Eigen::MatrixXd& targets) const {
        if (predictions.rows() != targets.rows() ||predictions.cols() != targets.cols()) {
            throw std::invalid_argument("MSE: prediction and target shape mismatch");
        }
        if (predictions.size() == 0) {
            throw std::invalid_argument("MSE: input cannot be empty");
        }
        if (!predictions.array().isFinite().all() ||!targets.array().isFinite().all()) {
            throw std::invalid_argument("MSE: inputs must be finite");
        }
    }
public:
    double forward(const Eigen::MatrixXd& predictions,const Eigen::MatrixXd& targets) const override {
        validateInputs(predictions, targets);
        return (predictions - targets).array().square().mean();
    }
    Eigen::MatrixXd backward(const Eigen::MatrixXd& predictions,const Eigen::MatrixXd& targets) const override {
        validateInputs(predictions, targets);
        return (2.0 * (predictions - targets) /static_cast<double>(predictions.size())).eval();
    }
};