% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file updates the dashboard displayed during model validation
% phase and final model training. 
%
% Input:
% - h: plot handle
% - epoch: current epoch number
% - train_loss: training loss 
% - train_f1: training f1-score
% - db_config: structure containing dashboard info

function update_dashboard(h, epoch, train_loss, train_f1, db_config)

    if ishandle(h.fig)
        figure(h.fig); 
    end
    
    if ~isempty(h.ax_loss)
        line_loss = findobj(h.ax_loss, 'DisplayName', db_config.model_name);
        if isempty(line_loss)
            line_loss = plot(h.ax_loss, NaN, NaN, 'Color', db_config.color, 'LineWidth', 1.5, 'DisplayName', db_config.model_name);
        end
        set(line_loss, 'XData', 1:epoch, 'YData', train_loss(1:epoch));
    end
   
    line_f1 = findobj(h.ax_f1, 'DisplayName', db_config.model_name);
    if isempty(line_f1)
        line_f1 = plot(h.ax_f1, NaN, NaN, 'Color', db_config.color, 'LineWidth', 1.5, 'DisplayName', db_config.model_name);
    end
    set(line_f1, 'XData', 1:epoch, 'YData', train_f1(1:epoch));

    drawnow limitrate;
end