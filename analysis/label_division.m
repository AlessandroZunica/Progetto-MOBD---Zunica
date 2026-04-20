% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file is used to show how the labels for the dataset are divided.

fileName = 'dataset/HTRU_2.csv';
data = readmatrix(fileName);

Y = data(:, end);

num_pulsar = sum(Y == 1);
num_noise = sum(Y == 0);
total = numel(Y);


perc_pulsar = (num_pulsar / total) * 100;
perc_noise = (num_noise / total) * 100;


figure('Name', 'Class Distribution HTRU2');
h = bar([num_noise, num_pulsar], 'FaceColor', 'flat');

h.CData(1,:) = [0.8 0.2 0.2]; 
h.CData(2,:) = [0 0.4470 0.7410]; 


set(gca, 'XTickLabel', {'Noise (0)', 'Pulsar (1)'});
ylabel('Sample Number');
title(['Class Distribution - Dataset HTRU2 (Total: ', num2str(total), ')']);
grid on;

text(1, num_noise, sprintf('%.1f%%', perc_noise), 'VerticalAlignment', 'bottom', 'HorizontalAlignment', 'center', 'FontWeight', 'bold');
text(2, num_pulsar, sprintf('%.1f%%', perc_pulsar), 'VerticalAlignment', 'bottom', 'HorizontalAlignment', 'center', 'FontWeight', 'bold');

fprintf('Pulsar found: %d (%.2f%%)\n', num_pulsar, perc_pulsar);
fprintf('Noise found: %d (%.2f%%)\n', num_noise, perc_noise);

saveas(gcf, 'graphs\class_distribution.png');