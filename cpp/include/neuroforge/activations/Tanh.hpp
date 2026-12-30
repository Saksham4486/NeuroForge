#pragma once
#include "activation.hpp"
class Tanh : public Activation {
public:
    Eigen::MatrixXd forward(const Eigen::MatrixXd& input) override {
        return input.array().tanh().matrix();
    }
};
