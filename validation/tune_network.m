% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file is used during the first part of the validation: it validates
% the various network configurations on a fixed set of training
% hyperparameters to find the best two between the configurations given.
%
% Input:
% - X_training: samples of training set
% - Y_training: labels of training set
% - networks_configurations: set of various network configurations
% - parameters_initializations: set of parameter initialization methods
% - db_config: structure containing dashboard info
%
% Output:
% - best_indices: indices of the best two configurations for the model
%
% NOTE: For "best two configurations" are intended the two with the highest 
% f1-score. 

function [best_indices] = tune_network(X_training, Y_training, networks_configurations, parameters_initializations, db_config)

    fid = fopen("validation\results\network_validation_res.txt", "a");
    today = string(datetime('today', 'Format', 'dd-MM-yyyy'));
    fprintf(fid, "=================================================================\n");
    fprintf(fid, "                  START BATCH RUN: %s\n", today);
    fprintf(fid, "=================================================================\n\n");

    train_hyperparams = enumeration('training_hyperparameters');

    train_params = zeros(numel(enumeration('training_hyperparameters')), 1);
    train_params(training_hyperparameters.ALPHA.Value) = 0.02;
    train_params(training_hyperparameters.BETA.Value) = 0.80;
    train_params(training_hyperparameters.NUM_EPOCHS.Value) = 50;
    train_params(training_hyperparameters.MINIBATCH_SIZE.Value) = 64;
    train_params(training_hyperparameters.REGULARIZATION_COEFFICIENT.Value) = 0.04;

    fprintf(fid, "\n------------------ Training hyperparameters ---------------------\n\n");
    for i = 1:numel(train_params)

        param_name = train_hyperparams(i).to_string;
        param_value = train_params(train_hyperparams(i).Value);
        fprintf(fid, "%s = %.2f\n", param_name, param_value);

    end

    fprintf(fid, "\nPositivity Threshold = 0.60\n");

    fprintf(fid, "\n------------------------------------------------------------------\n\n");
    
    net_configs = numel(networks_configurations);
    f1_history = zeros(net_configs,1);
     
    for m = 1: net_configs
        
        db_config.model_name = sprintf('Net %d', m);

        colors = lines(net_configs); 
        db_config.color = colors(m, :);

        n_model = m;

        current_config = networks_configurations{m};

        model_layers_neurons = current_config.neurons;
        model_layers_activations = current_config.activations;

        weights_init = parameters_initializations(m);

        current_network = neural_network_instance(model_layers_neurons, model_layers_activations,weights_init);

        [mean_f1_train, mean_f1_val, mean_precision_train, mean_precision_val, mean_recall_train, mean_recall_val] = k_fold_cross_validation(5, X_training, Y_training, current_network, train_params, db_config);

        print_model(n_model, model_layers_neurons,weights_init, mean_f1_train, mean_f1_val, mean_precision_train, mean_precision_val, mean_recall_train, mean_recall_val);
        
        f1_history(m) = mean_f1_val;
    end 

    [sorted_f1, sorted_idx] = sort(f1_history, 'descend');
    best_indices = sorted_idx(1:2);

    fprintf(fid,"The best configurations based on the F1 score are:\n");
    for i = 1:2
        fprintf(fid,"Configuration %d: F1 Score = %.4f\n", best_indices(i), sorted_f1(i));
    end

    fclose(fid);

end



        
    


    

