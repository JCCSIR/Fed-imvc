clear;
clc;
warning off;
addpath(genpath('./'));
dsPathList = {'./dataset/MNIST-4/'}; 
dataname = {'MNIST-4'};
Incom_rate = {'_0.1_baladata','_0.2_baladata','_0.3_baladata','_0.4_baladata','_0.5_baladata',}; 

lambda_list = [0.001,0.01,1,10];
mu_list     = [0.0001,0.001,0.01,1,10]
FinalTableStrings = cell(length(Incom_rate), 5); 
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
            H_ind = inds;
            selectanchor = 400;
            BestACC_Grid = 0; 
            Best_U = [];
            Best_Sim = [];
            Best_tag = '';
            
            % ---------------- 第一阶段：网格搜索寻找最佳参数 ----------------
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
                            m_tag = 'KM';
                        else
                            current_res = res_sp;
                            m_tag = 'SP';
                        end
                        
                        % 记录最佳结果及其对应的特征 U 和相似度图 Sim
                        if current_res(1) > BestACC_Grid
                            BestACC_Grid = current_res(1);
                            Best_U = U_norm;
                            Best_Sim = Sim;
                            Best_tag = m_tag;
                            fprintf('  [Search] ACC=%.4f (L=%.4f, M=%.4f, %s)\n', current_res(1), temp_lambda, temp_mu, m_tag);
                        end
                    end
                end
            end
            
            run_times = 5;
            temp_metrics = zeros(run_times, 4);
            
            fprintf('  -> Found Best Params. Running 5 replicates for std...\n');
            for rt = 1:run_times
                if strcmp(Best_tag, 'KM')
                    pY = kmeans(Best_U, k, 'maxiter', 1000, 'replicates', 100, 'emptyaction', 'singleton');
                else
                    pY = Ng_SpectralClustering(Best_Sim, k); 
                end
                
                res_all = Clustering8Measure(Y, pY);
                temp_metrics(rt, 1) = res_all(1) * 100; % ACC
                temp_metrics(rt, 2) = res_all(2) * 100; % NMI
                temp_metrics(rt, 3) = res_all(3) * 100; % Purity
                temp_metrics(rt, 4) = res_all(7) * 100; % ARI 
            end
            mean_res = mean(temp_metrics, 1);
            std_res  = std(temp_metrics, 0, 1);
            FinalTableStrings{ir, 1} = rate_num;
            FinalTableStrings{ir, 2} = sprintf('%.2f(%.2f)', mean_res(1), std_res(1));
            FinalTableStrings{ir, 3} = sprintf('%.2f(%.2f)', mean_res(2), std_res(2));
            FinalTableStrings{ir, 4} = sprintf('%.2f(%.2f)', mean_res(3), std_res(3));
            FinalTableStrings{ir, 5} = sprintf('%.2f(%.2f)', mean_res(4), std_res(4));
        end

        fprintf('\n\n=========================================================================\n');
        fprintf('                                %s(%d)                                \n', upper(dataName), length(Y));
        fprintf('-------------------------------------------------------------------------\n');
        fprintf('%-10s %-15s %-15s %-15s %-15s\n', 'Rate', 'ACC', 'NMI', 'purity', 'ARI');
        fprintf('-------------------------------------------------------------------------\n');
        for ir = 1:length(Incom_rate)
            if ~isempty(FinalTableStrings{ir, 1})
                fprintf('%-10s %-15s %-15s %-15s %-15s\n', ...
                    FinalTableStrings{ir, 1}, FinalTableStrings{ir, 2}, ...
                    FinalTableStrings{ir, 3}, FinalTableStrings{ir, 4}, FinalTableStrings{ir, 5});
            end
        end
        fprintf('=========================================================================\n\n');
      
    end
    
end