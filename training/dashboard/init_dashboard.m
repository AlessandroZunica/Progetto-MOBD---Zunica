% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file initialize the dashboard displayed during model validation
% phase and final model training. During validation phase it shows only the
% F1-score for each model.
%
% Input:
% - db_config: struct containg info for the dashboard
% - train_params: training hyperparameters to show on screen
% - neural_network: cell array containinf the neural network structure
%
% Output:
%- h: plot handle

function [h] = init_dashboard(db_config, training_hyperparams, neural_network)
    
    if db_config.is_validation
        fig_id = 1;
        fig_name = 'Dashboard 1: Model Validation';
    else
        fig_id = 2;
        fig_name = 'Dashboard 2: Final Model - Training';
    end

    h.fig = figure(fig_id); 
    set(h.fig, 'Name', fig_name, 'Color', 'w', 'Position', [100, 100, 1100, 700]);
    
    if isempty(findobj(h.fig, 'Tag', 'Initialized'))
        clf(h.fig);
        set(h.fig, 'Tag', 'Initialized');
    end

    if db_config.is_validation
        
        h.ax_f1 = subplot(2, 2, [1 3]); 
        hold on; 
        grid on;
        title('Model Comparision: F1-Score');
        ylabel('F1-Score'); 
        xlabel('Epochs');
        ylim([0 1.1]);
        h.ax_loss = []; 
    else
        
        h.ax_loss = subplot(2, 2, 3);
        hold on; 
        grid on;
        title('Loss Trend'); 
        ylabel('Loss'); 
        xlabel('Epochs');

        h.ax_f1 = subplot(2, 2, 1);
        hold on; 
        grid on;
        title('F1-Score Trend'); 
        ylabel('F1-Score'); 
        xlabel('Epoche');
        ylim([0 1.1]);
    end

    subplot(2, 2, [2, 4]); 
    axis off;
   
    alpha = training_hyperparams(training_hyperparameters.ALPHA.Value);
    beta = training_hyperparams(training_hyperparameters.BETA.Value);
    lambda = training_hyperparams(training_hyperparameters.REGULARIZATION_COEFFICIENT.Value);
    batch = training_hyperparams(training_hyperparameters.MINIBATCH_SIZE.Value);
    
    W = neural_network{neural_network_struct.WEIGHT_Mat.Value};
    neurons = [];
    for i = 1:numel(W) 
        neurons = [neurons, size(W{i}, 2)]; 
    end
    neurons = [neurons, size(W{end}, 1)];

    info_str = sprintf(['\\bfMODEL INFORMATIONS\\rm\n\n' ...
        '\\bfState:\\rm %s\n' ...
        '\\bfModel:\\rm %s\n\n' ...
        '\\bfHyperparameters:\\rm\n' ...
        ' - Learning Rate: %.4f\n' ...
        ' - Momentum: %.2f\n' ...
        ' - Regularization Coefficient: %.4f\n ' ...
        ' - MiniBatch Size: %d\n\n' ...
        '\\bfStructure:\\rm [%s]'], ...
        iif(db_config.is_validation, 'VALIDATION', ' FINAL TRAINING'), ...
        db_config.model_name, alpha, beta, lambda, batch, num2str(neurons));

    old_text = findobj(gcf, 'Tag', 'InfoText');
    if ~isempty(old_text)
        delete(old_text); 
    end

    h.text_handle = text(0.1, 0.9, info_str, 'FontSize', 11, 'VerticalAlignment', 'top', ...
                         'FontName', 'Helvetica', 'Tag', 'InfoText');
    
    legend(h.ax_f1, 'show', 'Location', 'southeast');
end

function res = iif(cond, r1, r2)
    if cond
        res = r1; 
    else
        res = r2; 
    end 
end