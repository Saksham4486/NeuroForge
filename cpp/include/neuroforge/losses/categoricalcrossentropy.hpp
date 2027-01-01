
#pragma once
#include <Eigen/Dense>
#include <stdexcept>
#include "neuroforge/losses/Loss.hpp"
class CategoricalCrossEntropy : public Loss {
private:
    static constexpr double EPSILON = 1e-7;
    static constexpr double TOLERANCE = 1e-6;
    void validateInputs(
        const Eigen::MatrixXd& predictions,const Eigen::MatrixXd& targets) const {
        if (predictions.rows() != targets.rows() ||predictions.cols() != targets.cols()) {
            throw std::invalid_argument("CCE: prediction and target shape mismatch");
        }
        if (predictions.rows() == 0 ||predictions.cols() < 2) {
            throw std::invalid_argument("CCE: need samples and at least 2 classes" );
        }
        if (!predictions.array().isFinite().all()) {
            throw std::invalid_argument("CCE: predictions must be finite");
        }
        if (!(predictions.array() >= 0.0 &&predictions.array() <= 1.0).all()) {
            throw std::invalid_argument("CCE: predictions must be in [0,1]");
        }
        if (!targets.array().isFinite().all()) {
            throw std::invalid_argument("CCE: targets must be finite" );
        }
        if (!(targets.array() == 0.0 ||targets.array() == 1.0).all()) {
            throw std::invalid_argument("CCE: targets must be one-hot encoded");
        }
        Eigen::VectorXd rowSums =targets.rowwise().sum();
        if (!(rowSums.array() == 1.0).all()) {
            throw std::invalid_argument("CCE: each target row must contain exactly one class");
        }
        Eigen::VectorXd probabilitySums =predictions.rowwise().sum();
        if (!((probabilitySums.array() - 1.0).abs() <= TOLERANCE).all()) {
            throw std::invalid_argument("CCE: each prediction row must sum to 1");
        }
    }

public:
    double forward(const Eigen::MatrixXd& predictions,const Eigen::MatrixXd& targets) const override {
        validateInputs(predictions, targets);
        const Eigen::ArrayXXd p =predictions.array().max(EPSILON).min(1.0);
        const Eigen::ArrayXXd t = targets.array();
        return -(t * p.log()).sum() /static_cast<double>(predictions.rows());
    }
    Eigen::MatrixXd backward(const Eigen::MatrixXd& predictions,const Eigen::MatrixXd& targets) const override {
        validateInputs(predictions, targets);
        const Eigen::ArrayXXd p =predictions.array().max(EPSILON).min(1.0);
        const Eigen::ArrayXXd t = targets.array();
        const Eigen::ArrayXXd gradient =-t / p /static_cast<double>(predictions.rows());
        return gradient.matrix();
    }
};
