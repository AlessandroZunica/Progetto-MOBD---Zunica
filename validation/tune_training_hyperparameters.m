% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file is used during the second phase of validation: given a series
% of possible values for training hyperparameters, executes an exstensive
% grid search on those values to find the best two combination for each
% model configuration given.
%
% Input: 
% - X_training: samples of training set
% - Y_training: labels of training set
% - networks_configurations: set of various network configurations
% - parameters_initializations: set of parameter initialization methods
% - alpha: vector of possible values for alpha
% - beta: vector of possible values for beta
% - lambda: vector of possible values for lambda
% - epoch: vector of possible values for the number of epochs
% - minibatch_size: vector of possible values for the minibatch size
%
% Output:
% - best_alpha: best value for alpha
% - best_beta: best value for beta
% - best_lambda: best value for lambda
% - best_epoch: best value for epochs
% - best_minibatch_size: best value for minibatch size

function [best_results] = tune_training_hyperparameters(X_training, Y_training, networks_configurations, parameters_initialization, alpha, beta, lambda, epoch, minibatch_size)

    fid = fopen("validation\results\hyperparameter_tuning_res.txt", "a");
    today = string(datetime('now', 'Format', 'dd-MM-yyyy HH:mm'));
    fprintf(fid, "=================================================================\n");
    fprintf(fid, "              START HYPERPARAMETER TUNING: %s\n", today);
    fprintf(fid, "=================================================================\n\n");

    fprintf(fid, "\nPositivity Threshold = 0.60\n");

    best_results = struct('model_idx', {}, 'best_params', {});
    
    for m = 1: numel(networks_configurations)

        current_config = networks_configurations{m};

        optimal_values = zeros(1,8);
        second_values = zeros(1,8);

        curr_net = neural_network_instance(current_config.neurons, current_config.activations, parameters_initialization(m));

        for a = alpha
            for b = beta
                for l = lambda
                    for e = epoch
                        for mb = minibatch_size

                            train_params = zeros(numel(enumeration('training_hyperparameters')), 1);
                            train_params(training_hyperparameters.ALPHA.Value) = a;
                            train_params(training_hyperparameters.BETA.Value) = b;
                            train_params(training_hyperparameters.NUM_EPOCHS.Value) = e;
                            train_params(training_hyperparameters.MINIBATCH_SIZE.Value) = mb;
                            train_params(training_hyperparameters.REGULARIZATION_COEFFICIENT.Value) = l;

                            [~, f1_val, ~, prec_val, ~, rec_val] = k_fold_cross_validation(5, X_training, Y_training, curr_net, train_params,[]);

                            curr_params = [a, b, l, e, mb, f1_val, prec_val, rec_val];

                            if f1_val > optimal_values(6)

                                second_values = optimal_values;
                                optimal_values = curr_params;

                            elseif f1_val > second_values(6)

                                second_values = curr_params;
                            
                            end
                        end
                    end
                end
            end
        end

        print_parameters(m,current_config.neurons, parameters_initialization(m), optimal_values, second_values);

        best_results(m).model_idx = m;
        best_results(m).best_params = [optimal_values; second_values];

    end

    fclose(fid);

end
        

