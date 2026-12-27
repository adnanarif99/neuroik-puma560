function Y = ann_forward(X, W)
%ANN_FORWARD Forward pass of the exported IKNet (no Deep Learning Toolbox).
% X: N x n_in raw features; W: struct from jsondecode(weights json).
Z = (X - W.x_mean(:)') ./ W.x_std(:)';
L = numel(W.layers);
for i = 1:L
    Wi = W.layers(i).W; bi = W.layers(i).b(:)';
    Z = Z * Wi' + bi;
    if i < L
        switch W.activation
            case 'tanh', Z = tanh(Z);
            case 'relu', Z = max(Z, 0);
            case 'silu', Z = Z ./ (1 + exp(-Z));
        end
    end
end
Y = Z .* W.y_std(:)' + W.y_mean(:)';
end
