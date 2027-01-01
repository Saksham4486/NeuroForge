#pragma once
#include<memory>
#include<stdexcept>
#include<utility>
#include"neuroforge/activations/Activation.hpp"
#include"neuroforge/layers/Layer.hpp"
class ActivationLayer:public Layer
{
    //so for now we will try to implement an adapter that lets and activation layer be used as a layer in the network
    public:
    explicit ActivationLayer(std::unique_ptr<Activation>activation):activation_(std::move(activation))
    {
        if(!activation_)
        {
            throw std::invalid_argument("ActivationLayer: activation cannot be null ");
        }
    }
    Eigen::MatrixXd forward(const Eigen::MatrixXd& input) override
    {
        return activation_->forward(input);
    }
    Eigen::MatrixXd backward(const Eigen::MatrixXd& outputgradient) override
    {
        return activation_->backward(outputgradient);
    }
    private:
        std::unique_ptr<Activation>activation_;
};

