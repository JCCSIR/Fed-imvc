clear;
clc;
warning off;
addpath(genpath('./'));

% ==========================================
% 1. 数据加载与预处理 (与原代码保持一致)
% ==========================================
dsPath = './dataset/UCI/'; 
dataName = 'UCI';
rate_name = '_0.1_baladata';

% 尝试加载数据
try
    fpath = strcat(dsPath, lower(dataName), rate_name, '.mat');
    if ~exist(fpath, 'file')
        fpath = strcat(dsPath, dataName, rate_name, '.mat');
    end
    load(fpath);
    fprintf('成功加载数据集: %s\n', fpath);
catch
    error('未找到数据文件，请检查路径。');
end

Y = gt;
numview = length(X);

% 行归一化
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
selectanchor = 180;

% ==========================================
% 2. 运行算法并记录目标函数值 (obj)
% ==========================================
% 【注意】这里请填入你在参数敏感性分析中找到的“最优”参数
best_lambda = 1;  
best_mu = 0.0001;     

fprintf('开始进行模型收敛性测试 (Lambda=%g, Mu=%g)...\n', best_lambda, best_mu);

% 仅运行一次，提取 obj 数组
[U, V, A, F, iter, obj] = miss_algo(X1, Y, selectanchor, best_lambda, best_mu, H_ind);

% ==========================================
% 3. 绘制高颜值学术风收敛曲线
% ==========================================
figure('Color', [1 1 1]); % 纯白背景

% 有些算法预分配了 obj 数组，可能会尾随很多 0，这里做一个简单的截断保护
if length(obj) > iter
    obj = obj(1:iter);
end

% 绘制折线图：带空心圆点标记
plot_iters = 1:length(obj);
hPlot = plot(plot_iters, obj, '-o', ...
    'LineWidth', 2, ...
    'MarkerSize', 6, ...
    'MarkerEdgeColor', [0.8500 0.3250 0.0980], ... % 橘红色点边缘
    'MarkerFaceColor', 'w', ...                    % 白色点填充 (空心效果)
    'Color', [0 0.4470 0.7410]);                   % 经典学术蓝线条

% 坐标轴与标签设置
xlabel('Iteration', 'FontSize', 14, 'FontWeight', 'bold');
ylabel('Objective Function Value', 'FontSize', 14, 'FontWeight', 'bold');

% 坐标轴美化
set(gca, 'FontSize', 12, 'LineWidth', 1.2, 'Box', 'on', 'TickDir', 'in');
grid on; % 开启网格辅助线

% 调整坐标轴范围，让曲线在图中居中好看一点
xlim([0, length(obj) + 1]);

% (可选) 如果你的目标函数值下降跨度极大（比如从 10^5 降到 10^1），
% 取消下面这行的注释，使用对数坐标系会让曲线看起来更清晰：
% set(gca, 'YScale', 'log');