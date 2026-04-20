% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file defines the ReLU (Rectified Linear Unit) activation function,
% commonly used in hidden layers.
%
% Input:
% - x: input value
%
% Output:
% - res: output of ReLU(x)

function [res] = relu(x)
    
    res = max(0,x);
    
end