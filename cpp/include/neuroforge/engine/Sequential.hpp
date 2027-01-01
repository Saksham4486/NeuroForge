#pragma once
#include<vector>
#include<memory>
#include "neuroforge/layers/Layer.hpp"
#include<Eigen/Dense>
#include<stdexcept>
#include<cstddef>
#include<utility>
class Sequential
{
    public :
        void add(std::unique_ptr<Layer>layer)
        {
            if(!layer)
            {
                throw std::invalid_argument("Sequential::add: Layer cannot be null");
            }
            layers_.push_back(std::move(layer));
            hasforwardpass=false;
        }
        Eigen::MatrixXd forward(const Eigen::MatrixXd& input)
        {
            if(layers_.empty())
            {
                throw std::logic_error("Sequential::forward: no layers in the network");
            }
            hasforwardpass=false;
            Eigen::MatrixXd output=input;
            for(auto& layer:layers_)
            {
                output=layer->forward(output);
            }
            hasforwardpass=true;
            return output;
        }
        Eigen::MatrixXd backward(const Eigen::MatrixXd& outputgradient)
        {
            if(hasforwardpass==false)
            {
                throw std::logic_error("Sequential::backward: forward must be called first");
            }
            Eigen::MatrixXd gradient=outputgradient;
            for(auto it=layers_.rbegin();it!=layers_.rend();++it)
            {
                gradient=(*it)->backward(gradient);
            }
            return gradient;
        }
        std::size_t layerCount()const
        {
            return layers_.size();
        }
        private :
        std::vector<std::unique_ptr<Layer>>layers_;
        bool hasforwardpass=false;
};