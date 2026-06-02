clc;
clear;
load deepOnet_data_A1_96.mat
load idx_A1_96.mat

mkdir('scaA1_eps2');

Epsilon=zeros(96,1,64,64);
for i = 1:size(trainIdx,2)
    Epsilon(trainIdx(i),:,:,:) = Epsilon_train(i,:,:,:);
end
for i = 1:size(testIdx,2)
    Epsilon(testIdx(i),:,:,:) = Epsilon_test(i,:,:,:);
end
Epsilon = squeeze(Epsilon);
for idx = 1 :96
    Epsilon_plot = squeeze(Epsilon(idx,:,:));
    figure;
    imagesc(Epsilon_plot);
    axis image;
    saveas(gcf, 'scaA1_eps2\eps_scaA1_'+string(idx), 'png');
    close all;
end