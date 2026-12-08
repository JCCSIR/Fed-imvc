function purity = CalculatePurity(Y, Y_pred)
    if size(Y, 1) == 1, Y = Y'; end
    if size(Y_pred, 1) == 1, Y_pred = Y_pred'; end
    labels = unique(Y_pred);
    n_samples = length(Y);
    correct_count = 0;
    for i = 1:length(labels)
        cluster_indices = (Y_pred == labels(i));
        cluster_labels = Y(cluster_indices);
        if ~isempty(cluster_labels)
            tbl = tabulate(cluster_labels);
            [max_count, ~] = max(tbl(:, 2)); 
            correct_count = correct_count + max_count;
        end
    end
    purity = correct_count / n_samples;
end