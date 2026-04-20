% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file defines the function to train the model
%
% Input:
% - X_training: features matrix for training samples
% - Y_training: labels vector for training samples
% - neural_network: cell array containing model's elements
% - training_hyperparameters:vector defining training hyperparameters
% - db_config: struct containg info for the dashboard
%
% Output:
% - trained_network: cell array containing trained network elements, with updated weights and biases

function [trained_network] = train_network(X_training, Y_training, neural_network, training_hyperparameters, db_config)

    if nargin < 5
        db_config = []; 
    end

    [W_trained, B_trained] = sgd_with_momentum(X_training, Y_training, neural_network, training_hyperparameters, db_config);

    trained_network = neural_network;
    trained_network{neural_network_struct.WEIGHT_Mat.Value} = W_trained;
    trained_network{neural_network_struct.BIAS_Vect.Value} = B_trained; 

end