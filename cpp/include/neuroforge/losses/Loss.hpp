#pragma once
#include<Eigen/Dense>
class Loss
{
    public:
        virtual ~Loss() = default;
        virtual double forward(const Eigen::MatrixXd& input, const Eigen::MatrixXd& target) const = 0;
};