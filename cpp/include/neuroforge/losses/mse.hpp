#pragma once
#include "neuroforge/losses/Loss.hpp"
#include<stdexcept>
class MSE:public Loss
{
    double forward(const Eigen::MatrixXd& predictions,const Eigen::MatrixXd& targets)const override{
        if(preditions.row(!=target.row())||predictions.cols()!=target.cols())
            throw std::invalid_argument("MSE::forward: shape mismatch");
        if(predictions.size()==0)
            throw std::invalid_argument("MSE::forward: empty input");
        return (predictions-target).array().square().mean();

    }
};
