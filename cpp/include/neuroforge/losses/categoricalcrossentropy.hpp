#pragma once
#include"neuroforge/losses/Loss.hpp"
#include<stdexcept>
class CategoricalCrossEntropy:public Loss
{public:
    double forward(const Eigen::MatrixXd& predictions,const Eigen::MatrixXd& target)const override
    {
        if(predictions.rows()!=target.rows()||predictions.cols()!=target.cols())
            {
                throw std::invalid_argument("CCE::forward: shape mismatch");
            }
        if(predictions.rows()==0||predictions.cols()<2)
            {
                throw std::invalid_argument("CCE::forward: need samples and at least 2 classes");
            }
        const auto t=target.array();
        if(!(t==0.0||t==1.0).all()||!(t.rowwise().sum()==1).all())
        {
            throw std::invalid_argument("CCE::forward: target must be one-hot");
        }
        if(predictions.array().isNaN().any())
        {
            throw std::invalid_argument("CCE::forward: prediction is NaN");
        }
        constexpr double eps=1e-7;
        const Eigen::ArrayXXd p=predictions.array().max(eps).min(1.0-eps);
        return -(t*p.log()).sum() / static_cast<double>(predictions.rows());
    }
};