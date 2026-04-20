% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file defines the derivative of the Sigmoid activation function
%
% Input:
% - x: Input value
%
% Output:
% - res: Output of dSigmoid(x)

function [res] = sigmoid_der(x)

   s = 1 ./ (1 + exp(-x));
   res = s .* (1 - s);

end