
#pragma once

#include <utility>
#include <stdexcept>
#include <Eigen/Dense>

struct Parameter {

    Eigen::MatrixXd value;
    Eigen::MatrixXd gradient;

    explicit Parameter(Eigen::Index rows, Eigen::Index cols)
        : value(validateDimension(rows),
                validateDimension(cols)),
          gradient(rows, cols) {

        value.setZero();
        gradient.setZero();
    }

    explicit Parameter(Eigen::MatrixXd initial)
        : value(validateInitial(std::move(initial))),
          gradient(Eigen::MatrixXd::Zero(
              value.rows(), value.cols())) {}

    void zeroGradient() {
        gradient.setZero();
    }

private:

    static Eigen::Index validateDimension(Eigen::Index size) {
        if (size <= 0) {
            throw std::invalid_argument(
                "Parameter: dimensions must be positive"
            );
        }

        return size;
    }

    static Eigen::MatrixXd validateInitial(Eigen::MatrixXd initial) {
        if (initial.rows() <= 0 || initial.cols() <= 0) {
            throw std::invalid_argument(
                "Parameter: initial matrix cannot be empty"
            );
        }

        return initial;
    }
};
