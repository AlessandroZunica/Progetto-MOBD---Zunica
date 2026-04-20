% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file implements the K-fold cross validation algorithm, used during
% the validation phase
%
% Input:
% - K: number of folds for cross validation
% - X: training set features(not normalized)
% - Y: training set labels
% - neural_network: cell array defining the model
% - training_hyperparameters: structure containing current training hyperparameters
% - db_config: struct containg info for the dashboard
%
% Output:
% - avg_f1_train: average f1-score on training set
% - avg_f1_val: average f1-score on validation set 
% - avg_precision_train: average precision on training set 
% - avg_precision_val: average precision on validation set
% - avg_recall_train: average recall on training set
% - avg_recall_val: average recall on validation set

function [avg_f1_train, avg_f1_val, avg_precision_train, avg_precision_val, avg_recall_train, avg_recall_val] = k_fold_cross_validation(K, X, Y, neural_network, training_hyperparameters, db_config)

    if nargin < 6
        db_config = []; 
    end

    if istable(X)
        X = table2array(X);
    end

    cv = cvpartition(Y, 'KFold', K);

    train_loss = zeros(K,1);
    val_loss = zeros(K,1);

    train_precision = zeros(K,1);
    val_precision = zeros(K,1);

    train_recall = zeros(K,1);
    val_recall = zeros(K,1);

    train_f1 = zeros(K,1);
    val_f1 = zeros(K,1);

    for k = 1: K

        tr_idx = training(cv, k);
        val_idx = test(cv, k);

        [X_train, X_val] = zscore(X(tr_idx, :), X(val_idx, :));
        Y_train = Y(tr_idx);
        Y_val = Y(val_idx);

        trained_model = train_network(X_train, Y_train, neural_network, training_hyperparameters, db_config);

        [Y_pred_train, ~, ~] = forward_propagation(X_train, trained_model);
        [Y_pred_val, ~, ~] = forward_propagation(X_val, trained_model);

        [train_loss(k), train_precision(k), train_recall(k), train_f1(k), ~] = compute_metrics(Y_pred_train, Y_train);
        [val_loss(k), val_precision(k), val_recall(k), val_f1(k), ~]= compute_metrics(Y_pred_val, Y_val);

    end

    avg_f1_train = mean(train_f1);
    avg_f1_val = mean(val_f1);
    avg_precision_train = mean(train_precision);
    avg_precision_val = mean(val_precision);
    avg_recall_train = mean(train_recall);
    avg_recall_val = mean(val_recall);

end