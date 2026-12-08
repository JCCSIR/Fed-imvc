function ari = CalculateARI(Y, Y_pred)
    if size(Y, 1) == 1, Y = Y'; end
    if size(Y_pred, 1) == 1, Y_pred = Y_pred'; end
    n = length(Y);
    N = crosstab(Y, Y_pred);
    a = sum(N, 2); 
    b = sum(N, 1); 
    Index = sum(sum(N .* (N - 1) / 2));
    sum_a = sum(a .* (a - 1) / 2);
    sum_b = sum(b .* (b - 1) / 2);
    ExpectedIndex = (sum_a * sum_b) / (n * (n - 1) / 2);
    MaxIndex = (sum_a + sum_b) / 2;
    if (MaxIndex - ExpectedIndex) == 0
        ari = 0;
    else
        ari = (Index - ExpectedIndex) / (MaxIndex - ExpectedIndex);
    end
end