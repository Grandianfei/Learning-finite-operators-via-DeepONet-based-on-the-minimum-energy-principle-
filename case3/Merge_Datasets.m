clc; clear;


fileList = {'Train_data_A1_847.mat', ...
            'Train_data_A3_847.mat', ...
            'Train_data_A4_847.mat', ...
            'Train_data_A5_847.mat'};


Matrix = [];
eps_all = [];
Ebz_all = [];


for i = 1:length(fileList)
    fileName = fileList{i};
    if exist(fileName, 'file')
        data = load(fileName);
        
        Matrix = [Matrix, data.Matrix];
        

        eps_all = [eps_all; data.eps_all];
        

        Ebz_all = [Ebz_all; data.Ebz_all];
    else
        warning('file not exist: %s', fileName);
    end
end


save_name = 'Train_data_Merged_All.mat';


save(save_name, 'Matrix', 'eps_all', 'Ebz_all', '-v7.3'); 