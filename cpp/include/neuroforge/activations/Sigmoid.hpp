#pragma once
#include "Activation.hpp"

class Sigmoid : public Activation
{
public:
    Eigen::MatrixXd forward(const Eigen::MatrixXd& input) override
    {
        return (1.0 / (1.0 + (-input.array()).exp())).matrix();
    }
};