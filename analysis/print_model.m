% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file prints on file 'network_validation_res.txt' the tested model
% configurations and their average metrics on training and validation sets.

% Input:
% - model_idx: index for the current model
% - model_neurons: vector of neurons for each layer
% - param_initialization: weight initialization method
% - mean_f1_training: mean of f1-score on training set
% - mean_f1_validation: mean of f1-score on validation set
% - mean_precision_training: mean of precision on training set
% - mean_precision_validation: mean of precision on validation set
% - mean_recall_training: mean recall on training set
% - mean_recall_validation: mean recall on validation set

function print_model(model_idx, model_neurons, param_initialization, mean_f1_training, mean_f1_validation, mean_precision_training, mean_precision_validation, mean_recall_training, mean_recall_validation)

    fid = fopen('validation\results\network_validation_res.txt', "a");
    
    fprintf(fid, "------------------------- Model %d ------------------------------\n", model_idx);
    fprintf(fid, "---------------- Neural Network configuration -------------------\n");

    fprintf(fid, "\nNeurons per layer: [%s]", num2str(model_neurons));
    fprintf(fid, "\nWeights initialization method: %s", param_initialization);
    fprintf(fid, "\n------------------------------------------------------------------\n");

    fprintf(fid, "------------------------ Results -----------------------------------\n");
    fprintf(fid, "Training F1-score: %.4f\n", mean_f1_training);
    fprintf(fid, "Validation F1-score: %.4f\n\n", mean_f1_validation);
    fprintf(fid, "Training precision: %.4f\n", mean_precision_training);
    fprintf(fid, "Validation precision: %.4f\n\n", mean_precision_validation);
    fprintf(fid, "Training recall: %.4f\n", mean_recall_training);
    fprintf(fid, "Validation recall: %.4f\n\n", mean_recall_validation);

    fprintf(fid, "------------------------------------------------------------------\n\n");
    fclose(fid);

end

    

    

