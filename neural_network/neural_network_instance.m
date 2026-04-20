% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%----------------------------------------------------------------------------------------------------------------------------

% This file describes how to instantiate a Neural Network, starting from
% informations abouts its layers
%
% Input:
% - layer_neurons: vector containing the neurons of each layer, input & output layer must be included 
% - activation_functions: vector containing the activation functions of each layer, output included
% - parameter_initialization: defines the method to initialiaze the parameters
%
% Output:
% - neural_network: cell array that describes the Neural Network defined

function [neural_network] = neural_network_instance(layer_neurons, activation_functions, parameter_initialization)

    neural_network = cell(4,1);

    num_hidden = numel(layer_neurons) - 2;

    Weights = cell(num_hidden + 1,1);
    Biases = cell(num_hidden + 1,1);
    Activs = cell(num_hidden + 1,1);
    Derivs = cell(num_hidden + 1,1);

    if ~strcmpi(parameter_initialization, "he_init")
        fprintf("%s : initialization method not supported.\n", parameter_initialization);
    end

    for l = 1: (num_hidden +1)

        layer = layer_definition(layer_neurons(l), layer_neurons(l+1), activation_functions(l), parameter_initialization);
        Weights{l} = layer{layer_struct.WEIGHTS.Value};
        Biases{l} = layer{layer_struct.BIAS.Value};
        Activs{l} = layer{layer_struct.ACTIVATION.Value};
        Derivs{l} = layer{layer_struct.ACTIVATION_DERIVATIVE.Value};

    end

    neural_network{neural_network_struct.WEIGHT_Mat.Value} = Weights;
    neural_network{neural_network_struct.BIAS_Vect.Value} = Biases;
    neural_network{neural_network_struct.ACTIVATION_Funcs.Value} = Activs;
    neural_network{neural_network_struct.ACTIVATION_Func_Derivs.Value} = Derivs;

end

