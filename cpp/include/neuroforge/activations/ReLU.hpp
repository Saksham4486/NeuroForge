#pragma once
#include "Activation.hpp"

class ReLU : public Activation
{private:
    Eigen::MatrixXd inputCache_;
    bool hasforwardpass=false;
public:
    Eigen::MatrixXd forward(const Eigen::MatrixXd& input) override
    {
        inputCache_ = input;
        hasforwardpass = true;
        return input.cwiseMax(0.0);
    }
    Eigen::MatrixXd backward(const Eigen::MatrixXd& outputgradient) override
    {
        if(hasforwardpass==false)
        {
            throw std::runtime_error("ReLU::backward: forward must be called first");
        }
        if(outputgradient.rows()!=inputCache_.rows()||outputgradient.cols()!=inputCache_.cols())
        {
            throw std::invalid_argument("ReLU::backward: gradient dimensions mismatch");
        }
        return (outputgradient.array() * (inputCache_.array() > 0).cast<double>()).matrix();
    }
};