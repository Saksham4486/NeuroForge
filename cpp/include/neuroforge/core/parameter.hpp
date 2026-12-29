#pragma once
#include<Eigen/Dense>
struct Parameter {
    Eigen::MatrixXd value;
    Eigen::MatrixXd gradient;
    Parameter(Eigen::Index rows, Eigen::Index cols)
        : value(Eigen::MatrixXd::Zero(rows, cols)),
          gradient(Eigen::MatrixXd::Zero(rows, cols)) {}
    explicit Parameter(Eigen::MatrixXd initial)
        : value(std::move(initial)),
          gradient(Eigen::MatrixXd::Zero(value.rows(), value.cols())) {}
    void zeroGradient() { gradient.setZero(); }
};