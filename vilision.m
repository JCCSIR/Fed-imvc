% =========================================================================
% AGDIMVC: 算法执行与可视化一键整合脚本
% =========================================================================
clear; clc; warning off; addpath(genpath('./'));

% 1. 配置参数
dsPath = './dataset/Digit4k/'; 
dataName = 'Digit4k';
rate_name = '_0.1_baladata'; 
lambda = 0.001; mu = 0.001; % 这里可以填写你搜出来的最佳参数
selectanchor = 500;

% 2. 加载数据
fpath = fullfile(dsPath, [lower(dataName), rate_name, '.mat']);
load(fpath); 
Y = gt; k = length(unique(Y)); numview = length(X); N = length(Y);

% 3. 数据预处理
X1 = X;
for v = 1:numview
    temp_X = double(X{v});
    if size(temp_X, 1) == N && size(temp_X, 2) ~= N, temp_X = temp_X'; end
    X1{v} = NormalizeFea(temp_X, 1); 
end

% 4. 运行算法 (使用最佳参数)
fprintf('正在运行 AGDIMVC 算法...\n');
[Best_U, V, A, F, iter, obj] = miss_algo(X1, Y, selectanchor, lambda, mu, inds);
Best_U = NormalizeFea(Best_U, 1);
[~, Y_pred] = max(Best_U, [], 2); % 获取聚类结果

fprintf('Generating visualization...\n');

rng('default') ;

mappedX = tsne(Best_U,...
    'NumDimensions',2,...
    'Perplexity',30,...
    'Standardize',true,...
    'LearnRate',500);

Y_pred = kmeans(Best_U,...
    k,...
    'Replicates',50,...
    'MaxIter',1000);

figure('Color','w',...
       'Position',[100 100 1000 450]);

subplot(1,1,1);
gscatter(mappedX(:,1),mappedX(:,2),Y_pred,lines(k),'.',12);
axis off;
legend off;     % 关闭图例

%sgtitle( 'FontSize',16,...
      % 'FontWeight','bold');