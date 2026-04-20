% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file defines the Sigmoid activation function, commonly used in the
% output layer of binary classificator.
%
% Input:
% - x: Input value
%
% Output:
% - res: Output of Sigmoid(x)

function [res] = sigmoid(x)

    res = 1 ./ (1 + exp(-x));

end 