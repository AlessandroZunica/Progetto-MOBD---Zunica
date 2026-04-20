% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file defines the He normal initialization method, in which weights
% are randomly chosen from a normal distribution with mean 0 and standard
% deviation squared root of 2 over the number of edges entering a neuron. 
% This corresponds to the number of columns in the Weight Matrix
%
% Input:
% - neurons: current layer neurons, equal to matrix's rows
% - inputs: inputs for each neuron, equal to matrix's columns

function [Weights] = he_initialization(neurons, inputs)
    
    std_dev = sqrt(2/inputs);
    Weights = randn(neurons,inputs) * std_dev;

end

