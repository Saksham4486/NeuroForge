#pragma once

#include <Eigen/Dense>
#include "neuroforge/core/parameter.hpp"

class Layer {
public:
    virtual ~Layer() = default;
    virtual Eigen::MatrixXd forward(const Eigen::MatrixXd& input) = 0;
};