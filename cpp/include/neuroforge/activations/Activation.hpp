#pragma once
#include <Eigen/Dense>

class Activation
{
public:
    virtual ~Activation() = default;
    virtual Eigen::MatrixXd forward(const Eigen::MatrixXd& input) = 0;
    virtual Eigen::MatrixXd backward(const Eigen::MatrixXd& outputgradient) = 0;
};