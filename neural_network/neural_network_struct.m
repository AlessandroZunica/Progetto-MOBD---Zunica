% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file define the structure of a Neural Network (NN) by enumerating
% its elements:
%
% - WEIGHT_Mat: Set of Weight Matrices
% - BIAS_Vect: Set of Bias Vector
% - ACTIVATION_Funcs: Set of Activation Functions
% - ACTIVATION_Funcs_Derivs: Set of Derivatives of Activation Functions

classdef neural_network_struct

    properties
        Value
    end

    enumeration

      WEIGHT_Mat (1)
      BIAS_Vect (2)
      ACTIVATION_Funcs (3)
      ACTIVATION_Func_Derivs (4)
      
    end

    methods
        function nn = neural_network_struct(val)
            nn.Value = val;
        end
    end
end