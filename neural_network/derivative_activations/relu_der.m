% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file defines the derivative of the ReLU activation function
%
% Input:
% - x: Input value
%
% Output:
% - res: Output of dReLU(x)

function [res] = relu_der(x)

    res = x > 0;

end 