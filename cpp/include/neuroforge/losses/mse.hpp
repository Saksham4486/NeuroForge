#pragma once
#include <stdexcept>
#include "neuroforge/losses/Loss.hpp"

class MSE : public Loss
{
public:
    double forward(const Eigen::MatrixXd& predictions, const Eigen::MatrixXd& targets) const override
    {
        if (predictions.rows() != targets.rows() || predictions.cols() != targets.cols())
            throw std::invalid_argument("MSE::forward: shape mismatch");
        if (predictions.size() == 0)
            throw std::invalid_argument("MSE::forward: empty input");
        return (predictions - targets).array().square().mean();
    }
};
