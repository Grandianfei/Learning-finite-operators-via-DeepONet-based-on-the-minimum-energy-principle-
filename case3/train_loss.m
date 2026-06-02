
clc
clear all
close all

addpath('E_pred');

titleFS = 22;    
axisFS = 18;     
labelFS = 18;    
colorbarFS = 16; 
fontName = 'Times New Roman';

load Train_data_Merged_All.mat
load deepOnet_data_C1_3388.mat
load E_train_pred_size_C1_3388.mat
load idx_C1_3388.mat

i = 1;
vertex = (Matrix{6,trainIdx(1,i)}+1)/2;
tri = Matrix{7,trainIdx(1,i)};
E_true = Matrix{5,trainIdx(1,i)};

figure(1);

set(gcf, 'Units', 'pixels', 'Position', [100 100 1400 450], 'Color', 'w');  

subplot(1,3,1);
PlotE(vertex,tri,abs(E_pred(i,1:coord_len_train(i)).'),0);
title('NN', 'FontSize', titleFS, 'FontName', fontName, 'FontWeight', 'bold');
set(gca, 'FontSize', axisFS, 'FontName', fontName);
h1 = colorbar; set(h1, 'FontSize', colorbarFS, 'FontName', fontName);

subplot(1,3,2);
PlotE(vertex,tri,abs(E_true),0);
title('True', 'FontSize', titleFS, 'FontName', fontName, 'FontWeight', 'bold');
set(gca, 'FontSize', axisFS, 'FontName', fontName);
h2 = colorbar; set(h2, 'FontSize', colorbarFS, 'FontName', fontName);

subplot(1,3,3);
PlotE(vertex,tri,abs(E_true-E_pred(i,1:coord_len_train(i)).'),0);
title('Residual', 'FontSize', titleFS, 'FontName', fontName, 'FontWeight', 'bold');
set(gca, 'FontSize', axisFS, 'FontName', fontName);

h3 = colorbar; 
set(h3, 'FontSize', colorbarFS, 'FontName', fontName);


temp3=0;
for i=1:size(E_pred,1)
    temp1=abs(Matrix{5,trainIdx(1,i)}-E_pred(i,1:coord_len_train(i)).');
    temp2=sum(temp1.^2);
    temp3=temp3+temp2;
end
mse=temp3/sum(coord_len_train);

fprintf('Mean Squared Error: %.4e\n', mse);

% exportgraphics(gcf, 'Field_Comparison.png', 'Resolution', 300);

