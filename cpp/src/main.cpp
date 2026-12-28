
#include <iostream>
#include <Eigen/Dense>

int main()
{
    Eigen::MatrixXd A(2, 3);
    Eigen::MatrixXd B(3, 2);

    A << 1, 2, 3,
         4, 5, 6;

    B << 7, 8,
         9, 10,
         11, 12;

    Eigen::MatrixXd C = A * B;

    std::cout << "Matrix A:\n" << A << "\n\n";
    std::cout << "Matrix B:\n" << B << "\n\n";
    std::cout << "Result:\n" << C << "\n";

    return 0;
}
