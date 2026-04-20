% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file defines how is composed a single layer of the Neural Network
%
% Input:
% - layer_neurons: number of neurons for the current layer
% - edge_to_next: number of neurons of next layer
% - activation_function: activation function of the layer
% - param_init: method to initialize the param of the layer
%
% Output:
% - layer: cell array containing elements that defines the layer

function [layer] = layer_definition(layer_neurons, edge_to_next, activation_function, param_initialization)
    
    if(strcmp(param_initialization, "he_init"))
        param_init = @he_initialization;
    else
        fprintf("%s initialization method not implemented yet\n", param_initialization);
    end

    layer = cell(4,1);

    Weights = param_init(edge_to_next,layer_neurons);
    Bias = zeros(edge_to_next,1);

    if(strcmpi(activation_function, "relu"))
        g = @relu;
        g_der = @relu_der;

    elseif(strcmpi(activation_function, "sigmoid"))
        g = @sigmoid;
        g_der = @sigmoid_der;
    end

    layer{layer_struct.WEIGHTS.Value} = Weights;
    layer{layer_struct.BIAS.Value} = Bias;
    layer{layer_struct.ACTIVATION.Value} = g;
    layer{layer_struct.ACTIVATION_DERIVATIVE.Value} = g_der;

end 

