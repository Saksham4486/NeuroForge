#pragma once
#include <Eigen/Dense>
#include <cmath>
#include <random>
#include <stdexcept>
#include "neuroforge/layers/Layer.hpp"
class Dense : public Layer {
private:
    static Eigen::Index validateDimension(Eigen::Index size) {
        if (size <= 0) {
            throw std::invalid_argument(
                "Dense: dimensions must be positive"
            );
        }

        return size;
    }
public:
    Dense(Eigen::Index inputSize,
          Eigen::Index outputSize,
          unsigned int seed = std::random_device{}())

        : inputSize_(validateDimension(inputSize)),
          outputSize_(validateDimension(outputSize)),
          weights_(inputSize_, outputSize_),
          bias_(1, outputSize_) {

        initialize(seed);
    }
    Eigen::MatrixXd forward(const Eigen::MatrixXd& input) override {
        if (input.cols() != inputSize_) {
            throw std::invalid_argument("Dense::forward: input has wrong number of columns");
        }
        if (input.rows() == 0) {
            throw std::invalid_argument("Dense::forward: input cannot be empty");
        }
        Eigen::MatrixXd output = input * weights_.value;
        output.rowwise() += bias_.value.row(0);
        return output;
    }
    Eigen::Index inputSize() const { return inputSize_; }
    Eigen::Index outputSize() const { return outputSize_; }

   const Parameter& weights() const { return weights_; }
const Parameter& bias() const { return bias_; }
private:
    void initialize(unsigned int seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<double> dist(0.0, std::sqrt(2.0 / static_cast<double>(inputSize_)));

        weights_.value = weights_.value.unaryExpr([&](double) { return dist(rng); });
        bias_.value.setZero();
    }
    Eigen::Index inputSize_;
    Eigen::Index outputSize_;
    Parameter weights_;
    Parameter bias_;
};