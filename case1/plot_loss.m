clc; clear; close all;

logfile = 'pidn_output_4114.txt';
txt = fileread(logfile);

pattern = 'Epoch\s+(\d+),\s+Total Loss:\s*([0-9eE\.\-\+]+),\s*test Loss\s*([0-9eE\.\-\+]+)';
tokens = regexp(txt, pattern, 'tokens');

n = numel(tokens);
epochs = zeros(n,1);
train_loss_raw = zeros(n,1);
test_loss_raw = zeros(n,1);

for k = 1:n
    epochs(k)         = str2double(tokens{k}{1});
    train_loss_raw(k) = str2double(tokens{k}{2});
    test_loss_raw(k)  = str2double(tokens{k}{3});
end


E_min_train = -7.7717310243 * (805 / 26); 

E_min_test = -7.7178800243 * 42;

train_res = abs(train_loss_raw - E_min_train) / abs(E_min_train);
test_res  = abs(test_loss_raw - E_min_test) / abs(E_min_test);
% ---------------------------------------------------

[best_val, best_idx] = min(test_res);
best_epoch = epochs(best_idx);

figure('Color','w','Position',[100 100 520 420]);

semilogy(epochs, train_res, 'b-', 'LineWidth', 1.5); hold on;
semilogy(epochs, test_res,  'r-', 'LineWidth', 1.5);
xline(best_epoch, 'k--', 'LineWidth', 1.2);

xlabel('Epoch');
ylabel('Relative Energy Residual'); 
title('Convergence Curve (Normalized)');

lgd = legend('Train Residual', 'Test Residual', sprintf('Best (%d)', best_epoch), ...
       'Location', 'northeast', 'Box', 'off');
lgd.FontName = 'Times New Roman';

set(gca, 'FontSize', 12, 'LineWidth', 1, 'FontName', 'Times New Roman');
grid on; box on;
xlim([0 max(epochs)]);

exportgraphics(gcf, 'loss_residual_curve.pdf', 'ContentType', 'vector');

fprintf('Best epoch based on residual = %d\n', best_epoch);