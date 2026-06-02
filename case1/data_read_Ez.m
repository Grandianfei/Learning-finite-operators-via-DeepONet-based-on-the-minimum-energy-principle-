clc; clear


load Train_data_A1_847.mat

max1=0;
max2=0;
nbr = size(Matrix,2);
for i = 1:nbr
    if (max1<size(Matrix{1,i},1))
        max1=size(Matrix{1,i},1);
    end
    if (max2<size(Matrix{4,i},1))
        max2=size(Matrix{4,i},1);
    end
    coord_len(i,1)=size(Matrix{4,i},1);
end

Ai = zeros(nbr,max1);
Aj = zeros(nbr,max1);
Av = zeros(nbr,max1);
b_all = zeros(nbr,max2);
Ez = zeros(nbr,max2);
xx = zeros(nbr,max2,2);

for i = 1:nbr
    Ai(i,1:size(Matrix{1,i},1))=Matrix{1,i}';
    Aj(i,1:size(Matrix{2,i},1))=Matrix{2,i}';
    Av(i,1:size(Matrix{3,i},1))=Matrix{3,i}.';
    b_all(i,1:size(Matrix{4,i},1)) = Matrix{4,i}.';
    Ez(i,1:size(Matrix{5,i},1)) = Matrix{5,i}.';
    xx(i,1:size(Matrix{6,i},1),:) = Matrix{6,i};
end

Epsilon = reshape(Ebz_all(:,:,:,1),nbr,1,128,128);

%随机划分数据集
pctTrain = 0.05;
testSize = round(nbr * pctTrain);
idx = randperm(nbr);
% 划分训练集和测试集
testIdx = idx(1:testSize);
%testIdx = idx(testSize+1:end);  % 前 a% 是测试集
trainIdx = idx(testSize+1:end);  % 其余是训练集

X_train = xx(trainIdx,:,:);
X_test  = xx(testIdx,:,:);

Epsilon_train = Epsilon(trainIdx, :, :,:);
Epsilon_test = Epsilon(testIdx, :, :,:);

Ez_train = Ez(trainIdx, :);
Ez_test = Ez(testIdx, :);

coord_len_train = coord_len(trainIdx, :);
coord_len_test = coord_len(testIdx, :);

Ai_train = Ai(trainIdx,:);
Aj_train = Aj(trainIdx,:);
Av_train = Av(trainIdx,:);

Ai_test = Ai(testIdx,:);
Aj_test = Aj(testIdx,:);
Av_test = Av(testIdx,:);

b_train = b_all(trainIdx,:);
b_test = b_all(testIdx,:);

% r_all = 0;
% for i = 1:size(trainIdx,2)
%     mask = (Ai_train(i,:) > 0) & (Aj_train(i,:) > 0);
%     A = sparse(Ai_train(i,mask),Aj_train(i,mask),Av_train(i,mask));
%     r = 1/2*Ez_train(i,1:coord_len(i))*A*Ez_train(i,1:coord_len(i)).'- Ez_train(i,1:coord_len(i))*b_train(i,1:coord_len(i)).';
%     r_all = r_all+r;
% end


r_all = 0;
for i = 1:size(Ez_train,1)
    mask = (Ai_train(i,:) > 0) & (Aj_train(i,:) > 0);
    A = sparse(Ai_train(i,mask),Aj_train(i,mask),Av_train(i,mask));
    r = 1/2*Ez_train(i,1:coord_len_train(i))*A*Ez_train(i,1:coord_len_train(i)).'- Ez_train(i,1:coord_len_train(i))*b_train(i,1:coord_len_train(i)).';
    r_all = r_all+r;
end
r_all=r_all/26;

r_all_test = 0;
for i = 1:size(Ez_test,1)
    mask = (Ai_test(i,:) > 0) & (Aj_test(i,:) > 0);
    A = sparse(Ai_test(i,mask),Aj_test(i,mask),Av_test(i,mask));
    r = 1/2*Ez_test(i,1:coord_len_test(i))*A*Ez_test(i,1:coord_len_test(i)).'- Ez_test(i,1:coord_len_test(i))*b_test(i,1:coord_len_test(i)).';
    r_all_test= r_all_test+r;
end


% i=1;
% vertex = (Matrix{6,i}+1)/2;
% tri = Matrix{7,i};
% PlotE(vertex,tri,real(Ez(i,1:coord_len(i)).'),0);


save('deepOnet_data_A1_847.mat', ...
     'X_train','X_test', ...
     'Epsilon_train','Epsilon_test', ...
     'Ez_train','Ez_test', ...
     'Ai_train','Ai_test', 'Aj_train','Aj_test','Av_train','Av_test', ...
     'b_train','b_test','coord_len_train','coord_len_test');      
save('idx_A1_847.mat','trainIdx','testIdx');