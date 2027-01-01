
#pragma once

#include <stdexcept>
#include <Eigen/Dense>
#include "neuroforge/losses/Loss.hpp"

class BCE : public Loss {
private:
    static constexpr double EPSILON = 1e-7;
    void validateInputs(
        const Eigen::MatrixXd& predictions,const Eigen::MatrixXd& targets) const {
        if (predictions.rows() != targets.rows() || predictions.cols() != targets.cols()) {
            throw std::invalid_argument("BCE: prediction and target shape mismatch");
        }
        if (predictions.size() == 0) {
            throw std::invalid_argument("BCE: input cannot be empty");
        }
        if (!predictions.array().isFinite().all()) {
            throw std::invalid_argument("BCE: predictions must be finite");
        }
        if (!(predictions.array() >= 0.0 &&predictions.array() <= 1.0).all()) {
            throw std::invalid_argument("BCE: predictions must be in [0,1]");
        }
        if (!targets.array().isFinite().all()) {
            throw std::invalid_argument("BCE: targets must be finite");
        }
        if (!(targets.array() >= 0.0 && targets.array() <= 1.0).all()) {
            throw std::invalid_argument("BCE: targets must be in [0,1]");
        }
    }
public:
    double forward(const Eigen::MatrixXd& predictions,const Eigen::MatrixXd& targets) const override
     {
        validateInputs(predictions, targets);
        const Eigen::ArrayXXd p =predictions.array().max(EPSILON).min(1.0 - EPSILON);
        const Eigen::ArrayXXd t = targets.array();
        return -(t * p.log() +(1.0 - t) * (-p).log1p()).mean();
    }
    Eigen::MatrixXd backward(const Eigen::MatrixXd& predictions,const Eigen::MatrixXd& targets) const override {
        validateInputs(predictions, targets);
        const Eigen::ArrayXXd p =
            predictions.array().max(EPSILON).min(1.0 - EPSILON);
        const Eigen::ArrayXXd t = targets.array();
        const Eigen::ArrayXXd gradient =
            (-(t / p) + (1.0 - t) / (1.0 - p)) /
            static_cast<double>(predictions.size());
        return gradient.matrix();
    }
};
