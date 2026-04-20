% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file prints on file 'hyperparameter_tuning_res.txt' the current
% model configuration, the optimal and the second optimal sets of training
% hyperparameters
%
% Input:

function print_parameters(model_idx,  model_neurons, param_initialization, optimal_parameters, second_parameters)

    fid = fopen("validation\results\hyperparameter_tuning_res.txt", "a");

    fprintf(fid, "---------------- Neural Network configuration %d ----------------\n", model_idx);
    fprintf(fid, "\nNeurons per layer: [%s]", num2str(model_neurons));
    fprintf(fid, "\nWeights initialization method: %s", param_initialization);
    fprintf(fid, "\n------------------------------------------------------------------\n");

    fprintf(fid, "\n---------------- Best training hyperparameters -----------------\n");
    fprintf(fid, "Learning Rate = %.4f\n", optimal_parameters(1));
    fprintf(fid, "Momentum Coefficient = %.4f\n", optimal_parameters(2));
    fprintf(fid, "Number of Epochs = %d\n", optimal_parameters(4));
    fprintf(fid, "Minibatch Size = %d\n", optimal_parameters(5));
    fprintf(fid, "Regularization Coefficient = %.4f\n", optimal_parameters(3));
    fprintf(fid, "\nValidation F1-score = %.4f\n", optimal_parameters(6));
    fprintf(fid, "Validation Precision = %.4f\n", optimal_parameters(7));
    fprintf(fid, "Validation Recall = %.4f\n", optimal_parameters(8));

    fprintf(fid, "------------------------------------------------------------------\n\n");

    fprintf(fid, "\n---------------- Second best training hyperparameters -----------------\n");
    fprintf(fid, "Learning Rate = %.4f\n", second_parameters(1));
    fprintf(fid, "Momentum Coefficient = %.4f\n", second_parameters(2));
    fprintf(fid, "Number of Epochs = %d\n", second_parameters(4));
    fprintf(fid, "Minibatch Size = %d\n", second_parameters(5));
    fprintf(fid, "Regularization Coefficient = %.4f\n", second_parameters(3));
    fprintf(fid, "\nValidation F1-score = %.4f\n", second_parameters(6));
    fprintf(fid, "Validation Precision = %.4f\n", second_parameters(7));
    fprintf(fid, "Validation Recall = %.4f\n", second_parameters(8));
    
    fprintf(fid, "------------------------------------------------------------------\n\n");
    fclose(fid);
end





    