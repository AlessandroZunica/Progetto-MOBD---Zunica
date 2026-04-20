% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file defines the Forward Propagation algorithm to predict a sample
%
% Input:
% - X: sample minibatch;
% - neural_network: cell array defining the neural network
%
% Output:
% - z: cell array of weighted sums for each layer neurons.
% - a: cell array of layer's exits.
%
% Note:
% The number of layer is obtained through thedimensions of W and the 
% weights matrices.

function [Y,z,a] = forward_propagation(X, neural_network)

    W = neural_network{neural_network_struct.WEIGHT_Mat.Value};
    B = neural_network{neural_network_struct.BIAS_Vect.Value};
    g = neural_network{neural_network_struct.ACTIVATION_Funcs.Value};

    if size(X, 2) == size(W{1}, 2)
        mbatch = size(X, 1);
        a_curr = X'; 
    else
        mbatch = size(X, 2);
        a_curr = X;  
    end

    n_layers = numel(W);
    z = cell(n_layers,1);
    a = cell(n_layers + 1,1);

    a{1} = a_curr;

    for l = 1: n_layers

        z{l} = W{l} * a{l} + repmat(B{l}, 1, mbatch);
        a{l+1} = g{l}(z{l});

    end

    Y = a{n_layers + 1};

end




    


    