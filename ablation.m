
clear; clc; warning off;
addpath(genpath('./'));

dsPath = './dataset/Digit4K/'; 
dataName = 'Digit4K';
rate_name = '_0.1_baladata'; 
optimal_lambda = 0.001;  
optimal_mu = 0.001;  
temp_anchor = 500;

ablation_settings = [
    1, 0, 0;  % Case 1: 仅包含 IS
    0, 1, 0;  % Case 2: 仅包含 CD
    1, 1, 0;  % Case 3: IS + CD
    1, 0, 1;  % Case 4: IS + CC
    0, 1, 1;  % Case 5: CD + CC
    1, 1, 1   % Case 6: 完整模型 (AGDIMVC)
];
num_cases = size(ablation_settings, 1);
run_times = 5; 
FinalResults = zeros(num_cases, 4); 

fprintf('================================================================\n');
fprintf(' Full 6-Case Ablation Study for %s (%s)\n', upper(dataName), rate_name);
fprintf('================================================================\n');
fprintf(' Case | IS  CD  CC |   ACC      NMI    PURITY     ARI  \n');
fprintf('----------------------------------------------------------------\n');

% 加载数据
fpath = strcat(dsPath, lower(dataName), rate_name, '.mat');
load(fpath);
Y = gt;
k = length(unique(Y)); 
numview = length(X);

X1 = X;
N = length(Y);
for v = 1:numview
    temp_X = double(X{v});
    if size(temp_X, 1) == N && size(temp_X, 2) ~= N
        temp_X = temp_X'; 
    end
    X1{v} = NormalizeFea(temp_X, 1); 
end
H_ind = inds;

for i = 1:num_cases
    flags = ablation_settings(i, :);

    [U, ~, ~, ~, ~, ~, ~] = miss_algo_ablation(X1, Y, temp_anchor, optimal_lambda, optimal_mu, H_ind, flags);
    
    U_norm = NormalizeFea(U, 1);
    temp_metrics = zeros(run_times, 4);
    
    for rt = 1:run_times
        stream = RandStream.getGlobalStream; reset(stream);
        try
            pY = kmeans(U_norm, k, 'maxiter', 1000, 'replicates', 20, 'emptyaction', 'singleton');
            res_all = Clustering8Measure(Y, pY);
            
            % 提取对应指标并转换为百分比格式
            temp_metrics(rt, 1) = res_all(1) * 100; % ACC
            temp_metrics(rt, 2) = res_all(2) * 100; % NMI
            temp_metrics(rt, 3) = res_all(3) * 100; % PURITY
            temp_metrics(rt, 4) = res_all(7) * 100; % ARI
        catch
            temp_metrics(rt, :) = zeros(1, 4);
        end
    end
    
    mean_res = mean(temp_metrics, 1);
    FinalResults(i, :) = mean_res;
    
    mIS = ' '; if flags(1), mIS = 'v'; end
    mCD = ' '; if flags(2), mCD = 'v'; end
    mCC = ' '; if flags(3), mCC = 'v'; end
    
    fprintf('  (%d) |  %s   %s   %s |  %5.2f    %5.2f    %5.2f    %5.2f\n', ...
        i, mIS, mCD, mCC, mean_res(1), mean_res(2), mean_res(3), mean_res(4));
end
fprintf('================================================================\n');

save('Ablation_6Cases_Final_Results.mat', 'FinalResults', 'ablation_settings');