clc; clear; close all;

load('deepOnet_data_C1_3388.mat'); 

load('E_train_pred_size_C1_3388.mat'); 
num_train = size(Ez_train, 1);
train_err = zeros(num_train, 1);
for i = 1:num_train
    Mi = coord_len_train(i);
    delta_val = Ez_train(i, 1:Mi) - E_pred(i, 1:Mi); 
    train_err(i) = mean(abs(delta_val).^2);
end
clear E_pred;

load('E_test_pred_size_C1_3388.mat'); 
num_test = size(Ez_test, 1);
test_err = zeros(num_test, 1);
for i = 1:num_test
    Mi = coord_len_test(i);
    delta_val = Ez_test(i, 1:Mi) - E_pred(i, 1:Mi); 
    test_err(i) = mean(abs(delta_val).^2);
end
clear E_pred;

fontName = 'Times New Roman';
axisFontSize = 16;      
labelFontSize = 20;     
legendFontSize = 16;   
lineWidth = 2.5;       

blueColor = [0.2, 0.4, 0.9];
redColor = [0.9, 0.2, 0.2];

fig = figure('Color','w','Position', [200 200 650 500]);
hold on; box on;

xmin = 10^floor(log10(min([train_err; test_err]))); 
xmax = 10^ceil(log10(max([train_err; test_err])));

nbins = 40;
edges = logspace(log10(xmin), log10(xmax), nbins+1);
binCenters = 10.^(log10(edges(1:end-1)) + diff(log10(edges))/2);

h1 = histogram(train_err, edges, 'Normalization', 'probability', ...
    'FaceColor', blueColor, 'EdgeColor', blueColor, 'FaceAlpha', 0.3, 'LineWidth', 1.0);
h2 = histogram(test_err, edges, 'Normalization', 'probability', ...
    'FaceColor', redColor, 'EdgeColor', redColor, 'FaceAlpha', 0.3, 'LineWidth', 1.0);

[counts1, ~] = histcounts(train_err, edges, 'Normalization', 'probability');
[counts2, ~] = histcounts(test_err, edges, 'Normalization', 'probability');

curve1 = smoothdata(counts1, 'gaussian', 10);
curve2 = smoothdata(counts2, 'gaussian', 10);

fine_x = logspace(log10(xmin), log10(xmax), 500);
interp_curve1 = interp1(binCenters, curve1, fine_x, 'pchip', 0);
interp_curve2 = interp1(binCenters, curve2, fine_x, 'pchip', 0);

p1 = plot(fine_x, interp_curve1, 'Color', blueColor, 'LineWidth', lineWidth);
p2 = plot(fine_x, interp_curve2, 'Color', redColor, 'LineWidth', lineWidth);

set(gca, 'XScale', 'log'); 

set(gca, 'TickDir', 'in', 'TickLength', [0.025 0.025], ...
    'FontName', fontName, 'FontSize', axisFontSize, 'LineWidth', 1.2);

xlabel('Mean Squared Error (MSE)', 'FontSize', labelFontSize, 'FontName', fontName, 'FontWeight', 'bold');
ylabel('Proportion', 'FontSize', labelFontSize, 'FontName', fontName, 'FontWeight', 'bold');

grid on;
ax = gca; 
ax.GridAlpha = 0.2; 
ax.MinorGridAlpha = 0.1;

lgd = legend([h1, h2, p1, p2], ...
    {'Train Data', 'Test Data', 'Train Fit', 'Test Fit'}, ...
    'Location', 'northeast', 'Box', 'off', 'FontSize', legendFontSize);
lgd.FontName = fontName;

xlim([xmin, xmax]);
curr_ylim = ylim;
ylim([0, max([counts1, counts2])*1.4]); 


exportgraphics(fig, 'MSE_Distribution_LargeFont.png', 'Resolution', 600);