% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file defines how the minibatches of samples for training are created
%
% Input:
% - X: Dataset features
% - Y: Dataset labels
% - batch_size: batch dimension
%
% Output:
% - batches: cell array containing the samples for the current epoch training

function [batches] = create_minibatches(X, Y, batch_size)
   
    num_samples = size(X, 1);
    
    idx = randperm(num_samples);
    X_shuffled = X(idx, :);
    Y_shuffled = Y(idx, :);
    
    num_batches = ceil(num_samples / batch_size);
    batches = cell(num_batches, 1);
    
    for i = 1:num_batches
   
        start_idx = (i-1) * batch_size + 1;
        end_idx   = min(i * batch_size, num_samples);
        
        batches{i} = struct('X', X_shuffled(start_idx:end_idx, :), 'Y', Y_shuffled(start_idx:end_idx, :)'); 
    end
end