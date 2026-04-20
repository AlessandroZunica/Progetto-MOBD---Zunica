% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file specifies the hyperparameters to train the model.
%
% - ALPHA: stepsize of SGD with momentum
% - BETA: momentum coefficient
% - NUM_EPOCHS: number of training epochs 
% - MINIBATCH_SIZE: dimension of minibatches
% - REGULARIZATION_COEFFICIENT: coefficient for regularization


classdef training_hyperparameters
    
    properties
        Value 
    end

    enumeration
        ALPHA (1)
        BETA (2)
        NUM_EPOCHS (3)
        MINIBATCH_SIZE(4)
        REGULARIZATION_COEFFICIENT(5)
    end


    methods
        function obj = training_hyperparameters(val)
            obj.Value = val;
        end

        function str = to_string(obj)
            
            switch obj
                case training_hyperparameters.ALPHA
                    str = 'Learning rate';
                case training_hyperparameters.BETA
                    str = 'Momentum coefficient';
                case training_hyperparameters.NUM_EPOCHS
                    str = 'Number of epochs';
                case training_hyperparameters.MINIBATCH_SIZE
                    str = 'Minibatch size';
                case training_hyperparameters.REGULARIZATION_COEFFICIENT
                    str = 'Regularization coefficient';
                otherwise
                    str = 'Unknown hyperparameter';
            end

        end
    end

end