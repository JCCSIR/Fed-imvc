% =========================================================================
% FedMVC (垂直联邦架构): 视图客户端突发故障下线容错性实验
% 适用算法: AGDIMVC (处理极端视图缺失)
% 数据集: Handwritten (默认 6 个视图 = 6 个客户端)
% =========================================================================
clear; clc; warning off;
addpath(genpath('./'));

fprintf('正在加载UCI数据集...\n');
try
    load('animal_0.1_baladata.mat'); 
catch
    load('animal_0.1_baladata.mat'); 
end

Y = gt; 
k = length(unique(Y)); 
numview = length(X); 
N = length(Y);

X1 = cell(1, numview);
for v = 1:numview
    temp_X = double(X{v});
    if size(temp_X, 1) == N && size(temp_X, 2) ~= N
        temp_X = temp_X'; 
    end
    X1{v} = NormalizeFea(temp_X, 1); 
end

if exist('inds', 'var')
    H_ind = inds;
else
    H_ind = ones(N, numview); 
end

total_clients = numview;
offline_scenarios = 0:(total_clients - 1); 
ResultTable = cell(length(offline_scenarios), 6);

best_anchor = 2000;
best_lambda = 10;
best_mu = 0.001;

rng('default'); 

for s = 1:length(offline_scenarios)
    num_offline = offline_scenarios(s);
    num_active = total_clients - num_offline;
    
    fprintf('\n-------------------------------------------------------------\n');
    fprintf('场景 %d: %d 个客户端(视图)下线 [ 剩余 %d 个视图在线 ]\n', s, num_offline, num_active);
    active_views = randperm(total_clients, num_active);
    active_views = sort(active_views);
    fprintf('  当前在线的客户端 ID: '); disp(active_views);
    X_active = cell(1, num_active);
    for i = 1:num_active
        X_active{i} = X1{active_views(i)};
    end
    H_ind_active = H_ind(:, active_views);
    try
        % 将幸存的视图传入算法进行聚类
        [U, V, A, F, iter, obj] = miss_algo(X_active, Y, best_anchor, best_lambda, best_mu, H_ind_active);
        
        U_norm = NormalizeFea(U, 1);
        pY = kmeans(U_norm, k, 'maxiter', 1000, 'replicates', 50, 'emptyaction', 'singleton');
        res = Clustering8Measure(Y, pY);
        
        acc = res(1) * 100;
        nmi = res(2) * 100;
        pur = res(3) * 100;
        ari = res(7) * 100;
        
    catch ME
        fprintf('  [警告] 算法运行失败: %s\n', ME.message);
        acc = 0; nmi = 0; pur = 0; ari = 0;
    end
    
    % 记录结果
    ResultTable{s, 1} = sprintf('%d', num_offline);
    ResultTable{s, 2} = sprintf('%d', num_active);
    ResultTable{s, 3} = sprintf('%.2f%%', acc);
    ResultTable{s, 4} = sprintf('%.2f%%', nmi);
    ResultTable{s, 5} = sprintf('%.2f%%', pur);
    ResultTable{s, 6} = sprintf('%.2f%%', ari);
end


fprintf('\n\n=========================================================================\n');
fprintf(' UCI Dataset Robustness Evaluation Table (Handwritten) \n');
fprintf('-------------------------------------------------------------------------\n');
fprintf('%-15s %-15s %-12s %-12s %-12s %-12s\n', ...
    'Offline', 'Active', 'ACC', 'NMI', 'PURITY', 'ARI');
fprintf('%-15s %-15s %-12s %-12s %-12s %-12s\n', ...
    'Clients', 'Clients', '(%)', '(%)', '(%)', '(%)');
fprintf('-------------------------------------------------------------------------\n');

for s = 1:size(ResultTable, 1)
    acc_val = strrep(ResultTable{s, 3}, ' ', '');
    nmi_val = strrep(ResultTable{s, 4}, ' ', '');
    pur_val = strrep(ResultTable{s, 5}, ' ', '');
    ari_val = strrep(ResultTable{s, 6}, ' ', '');
    
    fprintf('%-15s %-15s %-12s %-12s %-12s %-12s\n', ...
        ResultTable{s, 1}, ResultTable{s, 2}, acc_val, ...
        nmi_val, pur_val, ari_val);
end
fprintf('=========================================================================\n\n');