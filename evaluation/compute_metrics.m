% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file computes the metrics used to evalute the current model
% analyzed.
%
% Input: 
% - Y_pred: set of predicted labels
% - Y_true: set of correct labels
% 
% Output:
% - mean_loss: mean loss of current model
% - precision: precision metric of current model
% - recall: recall metric of current model
% - f1_score: f1 score of current model


function [mean_loss, precision, recall, f1_score, confusion_matrix] = compute_metrics(Y_pred, Y_true)
 
    loss = binary_cross_entropy(Y_pred, Y_true(:)');
    mean_loss = mean(loss);

    Y_pred_class = Y_pred >= 0.60;
    Y_true = Y_true(:)';

    TP = sum((Y_pred_class == 1) & (Y_true == 1));
    TN = sum((Y_pred_class == 0) & (Y_true == 0));
    FP = sum((Y_pred_class == 1) & (Y_true == 0));
    FN = sum((Y_pred_class == 0) & (Y_true == 1));

    if (TP + FP == 0)
        precision = 0;
    else 
        precision = TP / (TP + FP);
    end

    if (TP + FN == 0)
        recall = 0;
    else
        recall = TP / (TP + FN);
    end
    
    if (precision + recall == 0)
        f1_score = 0;
    else
        f1_score = 2 * (precision * recall) / (precision + recall);
    end
    confusion_matrix = [TN, FP; FN, TP];
end