% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file defines the Stochastic Gradient Descent Method with Momentum,
% 
% Input:
% - X_training: Set of samples for training
% - Y_training: Set of label for training
% - X_test: Set of samples for test
% - Y_test: Set of labels for test
% - neural_network: cell array defining the neural network
% - training_hyperparameters: vector of training hyperparameters
% - db_config: structure containing dashboard info
%
% Output:
% - W: Matrix with updated weights
% - B: Vector with updated biases

% X_test, Y_test, 

function [W, B] = sgd_with_momentum(X_training, Y_training, neural_network, train_hyperparams, db_config)

    W = neural_network{neural_network_struct.WEIGHT_Mat.Value};
    B = neural_network{neural_network_struct.BIAS_Vect.Value};
    

    alpha = train_hyperparams(training_hyperparameters.ALPHA.Value);
    beta = train_hyperparams(training_hyperparameters.BETA.Value);
    lambda = train_hyperparams(training_hyperparameters.REGULARIZATION_COEFFICIENT.Value);
    epochs = train_hyperparams(training_hyperparameters.NUM_EPOCHS.Value);
    mbatch_size = train_hyperparams(training_hyperparameters.MINIBATCH_SIZE.Value);

    n_layers = numel(W);

    W_prev = W;
    B_prev = B;

    h = [];
    if nargin > 4 && ~isempty(db_config)
        h = init_dashboard(db_config, train_hyperparams, neural_network);
    end

    train_loss_history = zeros(epochs, 1);
    train_f1_history = zeros(epochs, 1);

    for e = 1: epochs

        batches = create_minibatches(X_training, Y_training, mbatch_size);
        num_batches = numel(batches);
        loss_e = 0;

        for b = 1: num_batches

            X_batch = batches{b}.X;
            Y_batch = batches{b}.Y;
            current_mbacth_size = size(X_batch,1);

            [Y_pred, z, a] = forward_propagation(X_batch, neural_network);

            [grad_W, grad_B] = backpropagation_with_regularization(current_mbacth_size, Y_pred, Y_batch, neural_network, z, a, lambda);

            loss_e = loss_e + mean(binary_cross_entropy(Y_pred, Y_batch));

            W_nexti = cell(n_layers, 1);
            B_nexti = cell(n_layers, 1);
            
            for l = 1: n_layers

                W_nexti{l} =  W{l} - alpha * grad_W{l} + beta * (W{l} - W_prev{l});
                B_nexti{l} = B{l} - alpha * grad_B{l} + beta * (B{l} - B_prev{l});

            end

            W_prev = W;
            B_prev = B;

            W = W_nexti;
            B = B_nexti;

            neural_network{neural_network_struct.WEIGHT_Mat.Value} = W;
            neural_network{neural_network_struct.BIAS_Vect.Value} = B;

        end

        train_loss_history(e) = loss_e / num_batches;
        
        if ~isempty(h)
  
            [Y_pred_all, ~, ~] = forward_propagation(X_training, neural_network);
            [~, ~, ~, f1_e, ~] = compute_metrics(Y_pred_all, Y_training);
            train_f1_history(e) = f1_e;

            update_dashboard(h, e, train_loss_history, train_f1_history, db_config);
        end

    end

