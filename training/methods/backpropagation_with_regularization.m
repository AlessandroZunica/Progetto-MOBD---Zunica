% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file defines the Backpropagation algorithm for the error gradinet on
% a sample. This algorithm calculates the mean on the sums of minibath
% error gradinets and the l2 regularization gradient is added.
% 
% Input:
% - batch_size: minibatch dimension
% - Y_pred: vector of output predicted by the neural network
% - Y_batch: vector of label of current batch
% - neural_network: cell array containing network's elements
% - z: cell array of weighted sums for each layer neurons
% - a: cell array of layer's exits
% - lambda: regularization coefficient
% 
% Output:
% - grad_W: cell array containing error gradients on weights
% - grad_B: cell array containing error gradients on biases
%
% Note:
% For grad_W, the i-th cell represents the matrix of mean sum on error
% gradients on weights from layer i to layer i+1 for the minibatch.
% Similarly, for grad_B, is a vector of mean sum on error gradients on
% biases of layer i.

function [grad_W, grad_B] = backpropagation_with_regularization(batch_size, Y_pred, Y_batch, neural_network, z, a, lambda)
    
    W = neural_network{neural_network_struct.WEIGHT_Mat.Value};
    g_der = neural_network{neural_network_struct.ACTIVATION_Func_Derivs.Value};
    
    n_layers = numel(W);

    grad_W = cell(n_layers);
    grad_B = cell(n_layers);

    Y_pred = Y_pred(:)'; 
    Y_batch = Y_batch(:)';

    dE_dz = Y_pred - Y_batch;

    for l = n_layers: -1: 1

        grad_W{l} = (dE_dz * a{l}') / batch_size;
        grad_W{l} = grad_W{l} + l2_derivative(lambda, W{l});
        grad_B{l} = sum(dE_dz,2) / batch_size;

        if l > 1
            dg_dz = g_der{l-1}(z{l-1});
            dE_dz = (W{l}' * dE_dz) .* dg_dz;
        end
    
    end

end

