% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file contains the implementation of z-score method to normalize the
% features
%
% Input:
% - X_training: training sample matrix to normalize
% - X_test_ test sample matrix to normalize
%
% Output:
% - X_train_n: training sample matrix normalized
% - X_test_n: test sample matrix normalized

function [X_train_n, X_test_n] = zscore(X_training, X_test)
    
    mu = mean(X_training,1);
    sigma = std(X_training,0 ,1);

    sigma(sigma == 0) = 1;

    X_train_n = (X_training - mu) ./ sigma;
    X_test_n = (X_test - mu) ./ sigma;

end