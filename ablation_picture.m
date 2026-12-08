% =========================================================================
% AGDIMVC: 核心消融实验多指标折线图 
% =========================================================================
clear; clc;

%% 1. 注入你真实的消融实验数据 (来自你的终端截图)
% 行代表 Case 1~6，列依次代表 4 个指标: [ACC, NMI, PURITY, ARI]
data = [
    65.38, 63.19, 72.90, 55.01 ;  % Case 1 (IS)
    62.71, 49.20, 65.69, 45.28;  % Case 2 (CD)
    68.08, 50.58, 70.82, 54.62;  % Case 3 (IS+CD)
    65.38, 63.19, 72.90, 55.01;  % Case 4 (IS+CC)
    63.33, 60.19, 78.33, 60.53;  % Case 5 (CD+CC) 
    71.78, 67.74, 79.78, 64.00; % Case 6 (Full)
    
];

%% 2. 画布与基础设置
figure('Color', [1, 1, 1]); 
set(gcf, 'Position', [200, 200, 620, 450]); 
hold on;

% 莫兰迪高端学术配色 (前5个基础色，第6个完整模型用醒目的深色)
colors = [
    0.55, 0.55, 0.55;  % Case 1: 基础暗灰
    0.84, 0.44, 0.31;  % Case 2: 莫兰迪红
    0.24, 0.59, 0.44;  % Case 3: 极光柔绿
    0.78, 0.62, 0.18;  % Case 4: 哑光低奢金
    0.55, 0.35, 0.65;  % Case 5: 优雅灰紫
    0.18, 0.33, 0.59   % Case 6 (Ours): 显眼深海蓝 (AGDIMVC)
];

markers = {'x', 's', '^', 'v', 'd', 'o'};
line_styles = {':', '--', '--', '-.', '-.', '-'};
labels = {
    'IS', ...
    'CD', ...
    'IS+CD', ...
    'IS+CC', ...
    'CD+CC', ...
    'Full' ...
};

X_ticks = 1:4; % 横坐标 4 个聚类指标

%% 3. 绘制带有呼吸感的顶会折线
plot_handles = zeros(1, 6);
for i = 1:6
    % 特别加粗你的完整模型算法线(Case 6)
    if i == 6
        lw = 2.5; ms = 8.5; mfc = colors(i, :); % 你的模型采用实心高亮
    else
        lw = 1.6; ms = 7.0; mfc = 'w'; % 对比组采用精致的白色镂空
    end
    
    plot_handles(i) = plot(X_ticks, data(i, :), ...
        'LineStyle', line_styles{i}, ...
        'Color', colors(i, :), ...
        'LineWidth', lw, ...
        'Marker', markers{i}, ...
        'MarkerSize', ms, ...
        'MarkerEdgeColor', colors(i, :), ...
        'MarkerFaceColor', mfc);
end

%% 4. 坐标轴与细节打磨
ax = gca;
ax.FontName = 'Times New Roman';
ax.FontSize = 12;
ax.LineWidth = 1.2;
ax.Box = 'on';
ax.XColor = [0.15, 0.15, 0.15];
ax.YColor = [0.15, 0.15, 0.15];

xlim([0.8, 4.2]);
% 根据你的真实数据动态调整Y轴范围 (最低 46.98，最高 78.40)
ylim([40, 85]); 

% 🛠️ 关键对齐：横坐标精准映射你的 4 个指标
xticks(X_ticks);
xticklabels({'ACC', 'NMI', 'PURITY', 'ARI'});

ylabel('Clustering Performance (%)', 'FontSize', 13, 'FontName', 'Times New Roman', 'FontWeight', 'bold');

%% 5. 高端轻量化双向虚线网格
grid on;
ax.GridLineStyle = '--';
ax.GridColor = [0.8, 0.8, 0.8];
ax.GridAlpha = 0.5;

%% 6. 优雅的图例 (Legend) 排版 
lgd = legend(plot_handles, labels, ...
    'Location', 'SouthEast', ...  % 放在右下角，避免遮挡顶部的高分曲线
    'NumColumns', 2, ...          
    'Box', 'on');
lgd.FontName = 'Times New Roman';
lgd.FontSize = 10.5;

box on;
hold off;