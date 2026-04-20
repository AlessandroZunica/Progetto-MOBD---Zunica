% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file define the structure of a layer for the Neural Network by
% enumerating its elements
%
% - WEIGHTS: Matrix of weights of layer
% - BIAS: Bias vector for the layer
% - ACTIVATION: Activation function of the layer
% - ACTIVATIO_DERIVATIVE: Derivative of the layer's activation function

classdef layer_struct

    properties
        Value
    end

    enumeration

        WEIGHTS (1)
        BIAS (2)
        ACTIVATION (3)
        ACTIVATION_DERIVATIVE (4)
        
    end

    methods
        function obj = layer_struct(value)
            obj.Value = value;
        end
    end
end