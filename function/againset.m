function [UU,V,A,H,iter,obj,gamma] = miss_algo(X,Y,m,lambda,mu,H_ind)
%% Initialization
maxIter = 120;
numview = length(X);
numsample = size(Y,1);
k = length(unique(Y)); 

gamma = ones(numview,1)/numview;
[~,Z,r] = initialize(H_ind,m,numsample,numview); 
A = cell(1,numview);
D = cell(1,numview); 
f = zeros(m,1);
tao = zeros(1,numview);

% 初始化共享潜在表示 H (k * n)
% 这里的 H 对应数学公式里的 H，不是输入的 H_ind
LatentH = zeros(k, numsample); 
% 简单初始化 LatentH
LatentH = orth(rand(numsample, k))'; % k * n

% 初始化 D
for v = 1:numview
    D{v} = orth(rand(m, k)); % m * k
end

flag = 1;
iter = 0;

%% Optimization Loop
while flag
    iter = iter + 1;
    
    %% 1. Update A{v} (Anchors)
    for v = 1:numview
        M = X{v} * Z{v}';
        [Unew,~,Vnew] = svd(M,'econ');
        A{v} = Unew*Vnew';
    end
    
    %% 2. Update D{v} (Concept Dictionary) - [NEW]
    % Problem: min ||Z_v - D_v * LatentH||^2 s.t. D'D = I
    % Equivalent to max Tr(D_v' * Z_v * LatentH')
    for v = 1:numview
        Target = Z{v} * LatentH'; % m * k
        [Unew,~,Vnew] = svd(Target, 'econ');
        D{v} = Unew * Vnew';
    end
    
    %% 3. Update LatentH (Shared Representation) - [NEW]
    % Problem: min sum ||Z_v - D_v * LatentH||^2 s.t. HH' = I
    % Equivalent to max Tr(LatentH * sum(D_v' * Z_v)')
    M_H = zeros(numsample, k);
    for v = 1:numview
        M_H = M_H + (D{v}' * Z{v})'; % (k*n)' -> n*k
    end
    [Unew,~,Vnew] = svd(M_H, 'econ');
    LatentH = (Unew * Vnew')'; % k * n
    
    %% 4. Update Z{v} 
    for v = 1:numview
        term_recon = gamma(v)^2 * A{v}' * X{v};      % m * n
        term_factor = lambda * D{v} * LatentH;       % m * k * k * n -> m * n
        
        for j = 1:numsample
            numerator = term_recon(:,j) + term_factor(:,j);
            denominator = gamma(v)^2 * r{v}(j) + lambda + mu;
            
            val = numerator / denominator;
            Z{v}(:,j) = EProjSimplex_new(val);
        end
    end

    %% 5. Update Gamma
    sum1 = 0;
    for v =1:numview
        tao(v) = norm(X{v} - A{v} * (Z{v}.*repmat(r{v},m,1)),'fro')^2;
        sum1 = sum1 + 1/tao(v);
    end
    for v = 1:numview
        gamma(v) = 1/tao(v);
        gamma(v) = gamma(v)/sum1;
    end
    
    %% Objective & Convergence
    term_obj = 0;
    for v = 1:numview
        term_obj = term_obj + gamma(v)^2 * tao(v);
        % 新的分解损失项
        term_obj = term_obj + lambda * norm(Z{v} - D{v} * LatentH, 'fro')^2;
        term_obj = term_obj + mu * norm(Z{v},'fro')^2;
    end
    obj(iter) = term_obj;
    
    % 输出统一改成 LatentH 的转置，方便直接聚类
    H = LatentH'; % n * k
    
    if (iter>9) && (abs((obj(iter-1)-obj(iter))/abs(obj(iter-1)))<1e-6 || iter>maxIter || abs(obj(iter)) < 1e-6)
        UU = H; % Final output
        V = []; % Not used
        flag = 0;
    end
end
end