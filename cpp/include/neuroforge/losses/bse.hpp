#pragma once
#include <stdexcept>
#include "neuroforge/losses/Loss.hpp"

class BSE : public Loss
{
public:
    double forward(const Eigen::MatrixXd& predictions, const Eigen::MatrixXd& target) const override
    {
        if (predictions.rows() != target.rows() || predictions.cols() != target.cols())
            throw std::invalid_argument("BCE::forward: shape mismatch");
        if (predictions.size() == 0)
            throw std::invalid_argument("BCE::forward: empty input");

        const auto t = target.array();
        if (!(t >= 0.0 && t <= 1.0).all())
            throw std::invalid_argument("BCE::forward: target must be in [0,1]");
        if (predictions.array().isNaN().any())
            throw std::invalid_argument("BCE::forward: prediction is NaN");

        constexpr double eps = 1e-7;
        const Eigen::ArrayXXd p = predictions.array().max(eps).min(1.0 - eps);
        return -(t * p.log() + (1.0 - t) * (-p).log1p()).mean();
    }
};
