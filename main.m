% Main file for MOBD final project
%
% Student: Alessandro Zunica, matricola: 0376884
% A.Y. :2025/2026

%--------------------------------------------------------------------------

% Section 1: Loading the DataSet;
% Chosen DataSet: HTRU_2;

fileName = 'dataset/HTRU_2.csv';

try
    data = readtable(fileName, 'FileType','text', 'Delimiter', ',');
    disp('Loaded successfully as a text file!');
catch ME
    fprintf('Loading error: %s\n', ME.message);
end

if exist('data','var')
    data.Properties.VariableNames = {'Mean_IP', 'StdDev_IP',...
       'ExcKurt_IP', 'Skew_IP', 'Mean_DM', 'StdDev_DM', 'ExcKurt_DM',...
       'Skew_DM','IsPulsar'};
    data.IsPulsar = categorical(data.IsPulsar);

    disp('Chosen DataSet: HTRU_2');
    head(data)
end

%--------------------------------------------------------------------------

% Section 2: Division in TrainSet & TestSet
% Proportion to be used: 70/30, using 'rng' func to preserv data division

rng(1);

cv = cvpartition(data.IsPulsar, 'Holdout', 0.3);
trainSet = data(training(cv), :);
testSet = data(test(cv), :);

X_train = trainSet(:, 1:end-1);
Y_train = double(trainSet.IsPulsar) - 1; 

X_test = testSet(:, 1:end-1);
Y_test = double(testSet.IsPulsar) - 1;

delete(findobj(0, 'Tag', 'Initialized'));

%--------------------------------------------------------------------------

% Section 3: Hyperparameters tuning & Validation
% Validation Algorithm chosen is K-fold cross validation
%
% NOTE: Due to the grid search in the training hyperparams validation
% phase, it could take quite some time to complete the run of the project:
% the result of this phase are in the '.txt' files in 'validation\results'
% and are used in the completed versione of the project; uncomment this
% section only if you wish to see the complete run of this project.

% First phase validation: various network configurations and one set of
% training hyperparameters

%%input_n = size(X_train,2);
%%output_n = 1;

%%network_configs = {

    %%struct('neurons', [input_n, 64,32,16, output_n],'activations', ["relu", "relu", "relu", "sigmoid"]), ...
    %%struct('neurons', [input_n, 128,64,32, output_n],'activations', ["relu", "relu", "relu", "sigmoid"]), ...
    %%struct('neurons', [input_n, 256, 64, 16, output_n],'activations', ["relu", "relu", "relu", "sigmoid"]), ...
    %%struct('neurons', [input_n, 64,16, output_n],'activations', ["relu", "relu", "sigmoid"]), ...
    %%struct('neurons', [input_n, 128, output_n],'activations', ["relu", "sigmoid"]), ...

%%};

%%weights_init = ["he_init", "he_init", "he_init", "he_init", "he_init"];

%%db_config = struct('is_validation', true, 'model_name', 'Validation', 'color', [0, 0.447, 0.741]);

%%best_indices = tune_network(X_train, Y_train, network_configs, weights_init, db_config);

% Second phase validation: various training hyperparameters combinations on
% the two best neural network configurations

%5best_configs = network_configs(best_indices);
%%best_inits = weights_init(best_indices);

%%alphas = [0.001, 0.002, 0.005, 0.01];
%%betas = [0.8, 0.95];
%%lambdas = [0.004, 0.1];
%%epochs = [50, 100];
%%mbatch_sizes = [64, 128];

%%[best_results] = tune_training_hyperparameters(X_train, Y_train, best_configs, best_inits, alphas, betas, lambdas, epochs, mbatch_sizes);

%--------------------------------------------------------------------------

% Section 4.a: Dynamic Neural Network Initialization
% In this section, we use the results obtained directly from validation to
% dynamically initialize the neural network

% NOTE: If running full project, uncomment also this section.

% As the running configuration, we choose the one with highest f1-score

%%[~, best_m_idx] = max([best_results(1).best_params(1,6), best_results(2).best_params(1,6)]);

%%best_model = best_results(best_m_idx);
%%final_params = best_model.best_params(1, :); 

% Initialization of the Neural Network

%%final_config = network_configs{best_indices(best_model.model_idx)};
%%final_init = weights_init(best_indices(best_model.model_idx));

%%neural_network = neural_network_instance(final_config.neurons, final_config.activations, final_init);

%%train_params = zeros(numel(enumeration('training_hyperparameters')), 1);
%%train_params(training_hyperparameters.ALPHA.Value) = final_params(1);
%%train_params(training_hyperparameters.BETA.Value) = final_params(2);
%%train_params(training_hyperparameters.NUM_EPOCHS.Value) = final_params(4);
%%train_params(training_hyperparameters.MINIBATCH_SIZE.Value) = final_params(5);
%%train_params(training_hyperparameters.REGULARIZATION_COEFFICIENT.Value) = final_params(3);

%--------------------------------------------------------------------------

% Section 4.b: Static Neural Network Initialization
% In this section, we initialize statically the neural network, using
% values obtained from the validation

% NOTE: If running full project, comment this section using '%%' for 
% convenience.

input_n = size(X_train,2);
output_n = 1;

layer_neurons = [input_n, 64, 16, output_n];
layer_activations = ["relu", "relu", "sigmoid"];
param_init = "he_init";

train_params = zeros(numel(enumeration('training_hyperparameters')), 1);
train_params(training_hyperparameters.ALPHA.Value) = 0.001;
train_params(training_hyperparameters.BETA.Value) = 0.95;
train_params(training_hyperparameters.NUM_EPOCHS.Value) = 50;
train_params(training_hyperparameters.MINIBATCH_SIZE.Value) = 64;
train_params(training_hyperparameters.REGULARIZATION_COEFFICIENT.Value) = 0.004;

neural_network = neural_network_instance(layer_neurons, layer_activations, param_init);

%--------------------------------------------------------------------------

% Section 5: Training the Neural Network

% Normalizing the Training and Test sets

[X_train_n, X_test_n] = zscore(table2array(X_train), table2array(X_test));

% Actual training 

db_config = struct('is_validation', false, 'model_name', 'Final Model', 'color', [0, 0.447, 0.741]);


trained_model = train_network(X_train_n, Y_train, neural_network, train_params, db_config);

%--------------------------------------------------------------------------

% Section 6: Neural Network Evaluation
% Evaluation of the Neurla Network on the Test set

% Predicting Test set classes

[Y_pred_test, ~, ~] = forward_propagation(X_test_n, trained_model);

% Computing metrics 

[loss_final, prec_final, rec_final, f1_final, conf_matrix] = compute_metrics(Y_pred_test, Y_test);

% Draw comparision plot

val_metrics = [best_model.best_params(1, 6), best_model.best_params(1, 7), best_model.best_params(1, 8)];    

test_metrics = [f1_final, prec_final, rec_final];

metrics_names = {'F1-Score', 'Precision', 'Recall'};

figure('Name', 'Performance Comparision: Test vs Validation', 'Color', 'w');
data_to_plot = [val_metrics; test_metrics]'; 

b = bar(data_to_plot, 'grouped', 'EdgeColor', 'none');

b(1).FaceColor = [0.2 0.4 0.6]; 
b(2).FaceColor = [0.8 0.3 0.3]; 

set(gca, 'XTickLabel', metrics_names, 'FontSize', 11);
ylabel('Metric Value (0-1)');
title('Performance Comparision - Test & Validation Sets');
legend('Validation (Mean CV)', 'Test Set (Final Evaluation)', 'Location', 'northeastoutside');
grid on;
ylim([0 1.1]); 

xtick = get(gca, 'XTick');
for i = 1:numel(b)
    x = b(i).XEndPoints;
    y = b(i).YData;
    text(x, y, string(round(y, 4)), 'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'bottom', 'FontSize', 10, 'FontWeight', 'bold');
end

saveas(gcf, 'graphs\performance_evaluation.png');


