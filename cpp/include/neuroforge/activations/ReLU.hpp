#pragma once
#include "Activation.hpp"

class ReLU : public Activation
{
public:
    Eigen::MatrixXd forward(const Eigen::MatrixXd& input) override
    {
        return input.cwiseMax(0.0);
    }
};