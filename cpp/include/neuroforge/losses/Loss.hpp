#pragma once
#include<Eigen/Dense>
class Loss
{
    public:
        virtual ~Loss() = default;
        virtual double forward(const Eigen::MatrixXd& predictions, const Eigen::MatrixXd& targets) const = 0;
        virtual Eigen::MatrixXd backward(const Eigen::MatrixXd& predictions, const Eigen::MatrixXd& targets)const=0;
};