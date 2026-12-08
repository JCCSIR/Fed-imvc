function [UU, V, A, H, iter, obj, gamma] = miss_algo(X, Y, m, lambda, mu, H_ind)
%% 1. Initialization
maxIter = 500;
numview = length(X);
numsample = size(Y, 1);
c = length(unique(Y));
[~, ~, r] = initialize(H_ind, m, numsample, numview);
W = cell(1, numview);
Y_var = cell(1, numview);
E = cell(1, numview);
Z = cell(1, numview);
B = cell(1, numview);
m_k_list = zeros(numview, 1);

for v = 1:numview
    W{v} = repmat(r{v}, m, 1);
    obs_idx = find(r{v} == 1);
    m_k_list(v) = length(obs_idx);
    B{v} = zeros(m, numsample);
    if m_k_list(v) > 0
        X_obs = X{v}(:, obs_idx);
        actual_anchors = min(m, m_k_list(v));
        % 锚点采样
        rand_idx = randperm(m_k_list(v), actual_anchors);
        anchors = X_obs(:, rand_idx);
        dist_sq = pdist2(anchors', X_obs', 'euclidean').^2;
        % 强制 K-NN 稀疏化 (每个样本只连最近的 10 个锚点)
        k_nn = min(10, actual_anchors);
        [sort_dist, idx_sort] = sort(dist_sq, 1);
        sigma = mean(sort_dist(k_nn, :)) + eps; % 稳健核带宽
        prob_dense = exp(-dist_sq / (2 * sigma));
        prob_sparse = zeros(size(prob_dense));
        % 只保留 Top-K，其余暴力置 0
        for j = 1:length(obs_idx)
            prob_sparse(idx_sort(1:k_nn, j), j) = prob_dense(idx_sort(1:k_nn, j), j);
        end
        prob = bsxfun(@rdivide, prob_sparse, sum(prob_sparse, 1) + eps);
        B{v}(1:actual_anchors, obs_idx) = prob;
    end
end

B_sum = zeros(m, numsample);
for v = 1:numview
    B_sum = B_sum + B{v};
end
warning('off', 'all');

try
    pY_init = kmeans(B_sum', c, 'MaxIter', 50, 'EmptyAction', 'singleton');
    Y_init = full(sparse(pY_init, 1:numsample, 1, c, numsample)) + 0.1 * rand(c, numsample);
catch
    Y_init = rand(c, numsample) + 0.1;
end

for v = 1:numview
    Y_var{v} = Y_init;
    E{v} = rand(m, c) + eps;
    Z{v} = B{v};
end

m_total = sum(m_k_list);
Omega = rand(m, m); Omega = (Omega + Omega') / 2;
gamma = ones(numview, 1) / numview;
eta_Omega = 0.05;
flag = 1;
iter = 0;
obj = zeros(maxIter, 1);

%% 2. Iterative Optimization
while flag && iter < maxIter
    iter = iter + 1;
    grad_Omega_total = zeros(m, m);
    h_k_loss = zeros(numview, 1);
    
    for v = 1:numview
        % (1) Update Y_var^k
        numerator_Y = E{v}' * Z{v};
        denominator_Y = E{v}' * E{v} * Y_var{v} + Y_var{v} + 1e-8;
        Y_var{v} = Y_var{v} .* (numerator_Y ./ denominator_Y);
        
        % (2) Update E^k
        numerator_E = 4 * gamma(v) * mu * Omega * E{v} + 2 * Z{v} * Y_var{v}';
        denominator_E = 4 * gamma(v) * mu * E{v} * (E{v}' * E{v}) + 2 * E{v} * (Y_var{v} * Y_var{v}') + 1e-8;
        E{v} = E{v} .* sqrt(numerator_E ./ denominator_E);
        
        % (3) Update Z^k (限制更新步长，防止震荡)
        EY = E{v} * Y_var{v};
        U_k = W{v} .* ((lambda * B{v} + EY) / (lambda + 1)) + (1 - W{v}) .* EY;
        for j = 1:numsample
            Z{v}(:, j) = EProjSimplex_new(U_k(:, j));
        end
        
        % (4) 梯度与对齐损失
        diff_topo = E{v} * E{v}' - Omega;
        h_k_loss(v) = norm(diff_topo, 'fro')^2;
        grad_Omega_total = grad_Omega_total + (m_k_list(v) / (m_total + eps)) * (-2 * gamma(v) * mu * diff_topo);
    end
    
    % (5) Update Omega
    Omega = Omega - eta_Omega * grad_Omega_total;
    Omega = max(Omega, 0);
    Omega = (Omega + Omega') / 2;
    
    % (6) Update gamma
    inv_h = 1 ./ (h_k_loss + 1e-6);
    gamma = inv_h / sum(inv_h);
    gamma(gamma < 0.05) = 0.05; 
    gamma = gamma / sum(gamma);
    
    % =========================================================================
    % 🔥 新增：核心修复模块 —— 计算当前迭代的整体目标函数值 (Objective Value)
    % =========================================================================
    current_obj = 0;
    for v = 1:numview
        term_recon = norm(Z{v} - E{v} * Y_var{v}, 'fro')^2;      % 重构损失
        term_y_reg = norm(Y_var{v}, 'fro')^2;                   % Y的正则项
        term_data  = lambda * norm(W{v} .* (Z{v} - B{v}), 'fro')^2; % 观测数据约束项
        term_topo  = gamma(v) * mu * h_k_loss(v);               % 拓扑对齐损失
        
        current_obj = current_obj + term_recon + term_y_reg + term_data + term_topo;
    end
    obj(iter) = current_obj; % 存入数组
    % =========================================================================
    
    % 收敛判断
    if iter > 20
        if abs(h_k_loss(1)) < 1e-4 || iter >= maxIter
            flag = 0;
        end
    end
end

% 🔥 截断未使用的 0 空间 (如果算法提前收敛跳出)
obj = obj(1:iter); 

Y_consensus = zeros(c, numsample);
for v = 1:numview
    Y_consensus = Y_consensus + gamma(v) * Y_var{v};
end

% 输出
UU = Y_consensus';
H = UU;
A = E;
V = [];
end