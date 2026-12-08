clear;
clc;
warning off;
addpath(genpath('./'));

dsPathList = {'./dataset/animal/'}; 
dataname = {'animal'};
Incom_rate = {'_0.1_baladata'}; 

% 更新参数列表：从 10^-3 到 10^3
lambda_list = [1e-3, 1e-2, 1e-1, 1, 1e1, 1e2, 1e3]; 
mu_list     = [1e-3, 1e-2, 1e-1, 1, 1e1, 1e2, 1e3];

for pi = 1:length(dsPathList)
    dsPath = dsPathList{pi};
    
    for dsi = 1:length(dataname)
        dataName = dataname{dsi};
        
        for ir = 1:length(Incom_rate)
            rate_name = Incom_rate{ir};
            rate_num = regexp(rate_name, '0\.\d+', 'match', 'once'); 
            
            fprintf('\n================================================\n');
            fprintf('Start: %s | Rate: %s\n', dataName, rate_num);
            try
                fpath = strcat(dsPath, lower(dataName), rate_name, '.mat');
                if ~exist(fpath, 'file')
                    fpath = strcat(dsPath, dataName, rate_name, '.mat');
                end
                load(fpath);
            catch
                fprintf('Skipping: File %s not found.\n', fpath);
                continue;
            end
            
            Y = gt;
            k = length(unique(Y)); 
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
            selectanchor = 200 0;
            
            % =========================================================
            % 1. 初始化数据矩阵 (用于绘图)
            % =========================================================
            ACC_Matrix = zeros(length(lambda_list), length(mu_list));
            
            % ---------------- 网格搜索 ----------------
            for ichor = 1:length(selectanchor)
                temp_anchor = selectanchor(ichor);
                
                for il = 1:length(lambda_list)
                    for im = 1:length(mu_list)
                        temp_lambda = lambda_list(il);
                        temp_mu = mu_list(im);
                        
                        [U,V,A,F,iter,obj] = miss_algo(X1,Y,temp_anchor,temp_lambda,temp_mu,H_ind);
                        
                        U_norm = NormalizeFea(U, 1);
                        stream = RandStream.getGlobalStream; reset(stream);
                        
                        try
                            pY_km = kmeans(U_norm, k, 'maxiter', 1000, 'replicates', 20, 'emptyaction', 'singleton');
                            res_km = Clustering8Measure(Y, pY_km);
                        catch
                            res_km = zeros(1,8);
                        end
                        
                        try
                            Sim = U_norm * U_norm';
                            Sim = abs(Sim) .^ 2; 
                            pY_sp = Ng_SpectralClustering(Sim, k);
                            res_sp = Clustering8Measure(Y, pY_sp);
                        catch
                            res_sp = zeros(1,8);
                        end
                        
                        if res_km(1) >= res_sp(1)
                            current_res = res_km;
                        else
                            current_res = res_sp;
                        end
                        
                        % 核心：存入矩阵 (乘以100转换为百分比)
                        ACC_Matrix(il, im) = current_res(1) * 100; 
                    end
                end
            end
            
            % =========================================================
            % 2. 核心绘图模块：高颜值 3D 渐变色柱状图
            % =========================================================
            figure('Color', [1 1 1]); 
            hBar = bar3(ACC_Matrix, 0.5); 
            
            for k_bar = 1:length(hBar)
                zdata = hBar(k_bar).ZData;
                hBar(k_bar).CData = zdata;       
                hBar(k_bar).FaceColor = 'interp'; 
            end
            
            colormap(turbo); 
            
            % 3. 标签模块：在柱状图顶部添加数值
            [rows, cols] = size(ACC_Matrix);
            z_max = max(ACC_Matrix(:));
            offset = z_max * 0.02; 
            
            for r = 1:rows
                for c = 1:cols
                    val = ACC_Matrix(r, c);
                    text(c, r, val + offset, sprintf('%.2f', val), ...
                        'HorizontalAlignment', 'center', ...
                        'VerticalAlignment', 'bottom', ...
                        'FontSize', 9, ...
                        'FontWeight', 'bold', ...
                        'Color', [0.2 0.2 0.2]); 
                    hold on;
                    plot3(c, r, val, 'kx', 'MarkerSize', 4);
                end
            end
            
            % =========================================================
            % 4. 坐标轴美化 (核心修改：科学计数法 TeX 格式)
            % =========================================================
            % X 轴：对应 mu_list
            set(gca, 'XTick', 1:length(mu_list));
            mu_labels = cell(1, length(mu_list));
            for im = 1:length(mu_list)
                % 利用 log10 提取指数部分，例如 0.001 提取出 -3
                exponent = round(log10(mu_list(im))); 
                mu_labels{im} = sprintf('10^{%d}', exponent);
            end
            % 显式开启 TeX 解析器并应用标签
            set(gca, 'TickLabelInterpreter', 'tex');
            set(gca, 'XTickLabel', mu_labels, 'FontSize', 11, 'FontWeight', 'bold');
            xlabel('\mu', 'FontSize', 14, 'FontWeight', 'bold');
            
            % Y 轴：对应 lambda_list
            set(gca, 'YTick', 1:length(lambda_list));
            lambda_labels = cell(1, length(lambda_list));
            for il = 1:length(lambda_list)
                exponent = round(log10(lambda_list(il)));
                lambda_labels{il} = sprintf('10^{%d}', exponent);
            end
            set(gca, 'YTickLabel', lambda_labels, 'FontSize', 11, 'FontWeight', 'bold');
            ylabel('\lambda', 'FontSize', 14, 'FontWeight', 'bold');
            
            % Z 轴设置
            zlabel('ACC (%)', 'FontSize', 12, 'FontWeight', 'bold');
            zlim([0, max(ACC_Matrix(:)) * 1.15]); 
            
            % 5. 视角调整
            view(-45, 30); 
            grid on; 
            
        end
    end
end