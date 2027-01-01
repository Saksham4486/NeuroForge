#pragma once
#include "Activation.hpp"

class Sigmoid : public Activation
{private:
    Eigen::MatrixXd outputCache_;
    bool hasForwardPass_ = false;
public:
    Eigen::MatrixXd forward(const Eigen::MatrixXd& input) override
    {
        outputCache_ = (1.0 / (1.0 + (-input.array()).exp())).matrix();
        hasForwardPass_ = true;
        return outputCache_;
    }
    Eigen::MatrixXd backward(const Eigen::MatrixXd& outputgradient) override
    {
        if(!hasForwardPass_)
        {
            throw std::runtime_error("Sigmoid::backward: forward must be called first");
        }
        if(outputgradient.rows()!=outputCache_.rows()||outputgradient.cols()!=outputCache_.cols())
        {
            throw std::invalid_argument("Sigmoid::backward: gradient dimensions mismatch");
        }
        return (outputgradient.array() * outputCache_.array() * (1.0 - outputCache_.array())).matrix();
    }
};