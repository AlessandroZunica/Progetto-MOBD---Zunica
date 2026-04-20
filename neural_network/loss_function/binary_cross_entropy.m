% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file implements the Binary Cross Entropy (BCE) loss function
%
% Input: 
% - Y_pred: vector of classifier prediction
% - Y_true: vector of dataset labels
%
% Output:
% - loss: loss vector on input samples

function [loss] = binary_cross_entropy(Y_pred, Y_true)

    if(numel(Y_pred) ~= numel(Y_true))
        
        error("Couldn't compute loss function because Y_predicted and Y_actual had different size");
    
    end

    epsilon = 1e-15;
    Y_pred = max(min(Y_pred, 1-epsilon), epsilon);

    loss = -Y_true .* log(Y_pred) - ( 1 - Y_true) .* log( 1 - Y_pred);
 
end