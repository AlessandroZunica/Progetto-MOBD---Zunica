% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file defines the gradient for l2 norm
%
% Input:
% - lambda: regularization parameter
% - W: matrix of weights (parameters)
%
% Output:
% - l2_deriv: matrix of partial derivatives for l2 norm on parameters values

function [l2_deriv] = l2_derivative(lambda, W)

    l2_deriv = 2 * lambda * W;
end