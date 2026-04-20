% File for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% This file is used to show how different are the scale of values for the
% features.


    data = readtable('HTRU_2.csv');
    X = data(:, 1:end-1);

feature_names = { ...
    'Mean of Integrated Profile', 'SD of Integrated Profile', ...
    'Excess Kurtosis of Int. Profile', 'Skewness of Int. Profile', ...
    'Mean of DM-SNR Curve', 'SD of DM-SNR Curve', ...
    'Excess Kurtosis of DM-SNR', 'Skewness of DM-SNR'};


for feature = 1:length(feature_names)

    feature_values = X{:, feature};
   
    [unique_vals, ~, ic] = unique(feature_values);
    values_counts = accumarray(ic, 1);
    
    figure;
    bar(unique_vals, values_counts);

    title(['Values distribution - ' feature_names{feature}]);
    xlabel('Values');
    ylabel('Frequency');
    
    saveas(gcf, ['graphs\graph_' feature_names{feature} '.png']);

end
