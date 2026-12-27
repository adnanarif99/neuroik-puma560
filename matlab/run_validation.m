%RUN_VALIDATION MATLAB cross-validation of the Python NeuroIK pipeline.
% Run from the repo root:  matlab -batch "cd matlab; run_validation"
% Inputs : data/test_subset.csv (poses + ground-truth joints, from Python)
%          data/ann_weights_<exp>.json and data/ann_pred_<exp>.csv (from scripts/05_export_for_matlab.py)
% Outputs: results/matlab_validation.json, results/matlab_comparison.csv
clear; clc; P = puma560_params();
D = readmatrix(fullfile('data','test_subset.csv'), 'NumHeaderLines', 1);
N = size(D,1); q_true = D(:,2:7); p_py = D(:,8:10); R_py = D(:,11:19);
fprintf('Loaded %d test poses\n', N);
out = struct(); out.matlab_version = version; out.n = N;

% 1) Independent FK vs Python FK
fkErr = zeros(N,1); T_all = zeros(4,4,N);
for i = 1:N
    T = puma_fk(q_true(i,:), P); T_all(:,:,i) = T;
    Rp = reshape(R_py(i,:), 3, 3)';
    fkErr(i) = max([abs(T(1:3,4) - p_py(i,:)'); reshape(abs(T(1:3,1:3) - Rp), [], 1)]);
end
out.fk_max_abs_diff_vs_python = max(fkErr);
fprintf('FK max |MATLAB - Python| = %.3e\n', out.fk_max_abs_diff_vs_python);

% 2) Analytical IK: all valid solutions reproduce the pose; ground truth recovered
tic; pe = []; rec = zeros(N,1); nvalid = zeros(N,1);
for i = 1:N
    [Q, v] = puma_ik_analytical(T_all(:,:,i), P); nvalid(i) = sum(v);
    for k = find(v)'
        Tk = puma_fk(Q(k,:), P); pe(end+1) = norm(Tk(1:3,4) - T_all(1:3,4,i)); %#ok<SAGROW>
    end
    dq = mod(Q(v,:) - q_true(i,:) + pi, 2*pi) - pi;
    rec(i) = min(max(abs(dq), [], 2));
end
tA = toc;
ns = abs(q_true(:,5)) > 1e-3;
out.analytical_max_pos_err_m = max(pe);
out.analytical_max_joint_recovery_err_rad_nonsingular = max(rec(ns));
out.analytical_mean_valid_solutions = mean(nvalid);
out.analytical_time_per_pose_8sol_us = 1e6*tA/N;
fprintf('Analytical: max pos err %.3e m, recovery %.3e rad, %.1f us/pose (8 sol)\n', max(pe), max(rec(ns)), 1e6*tA/N);

% 3) Numerical LM from qn on the first 1000 poses
M = min(1000, N); okv = false(M,1); itv = zeros(M,1); tic;
for i = 1:M
    [~, okv(i), itv(i)] = puma_ik_lm(T_all(:,:,i), P.qn, P);
end
tN = toc;
out.lm_qn_success_rate = mean(okv); out.lm_qn_median_iters = median(itv);
out.lm_qn_time_per_pose_us = 1e6*tN/M;
fprintf('LM from qn: success %.3f, median iters %g, %.0f us/pose\n', mean(okv), median(itv), 1e6*tN/M);

% 4) ANN: re-run inference in MATLAB from exported weights; compare with Python; FK errors
files = dir(fullfile('data','ann_weights_*.json'));
rows = {};
for f = 1:numel(files)
    exp = erase(erase(files(f).name, 'ann_weights_'), '.json');
    W = jsondecode(fileread(fullfile('data', files(f).name)));
    X = annFeatures(T_all, W.input_mode);
    tic; Y = ann_forward(X, W); tI = toc;
    if strcmp(W.output_mode, 'sincos'), q_ann = atan2(Y(:,1:6), Y(:,7:12)); else, q_ann = Y; end
    q_pyann = readmatrix(fullfile('data', ['ann_pred_' exp '.csv']), 'NumHeaderLines', 1);
    dpy = max(abs(mod(q_ann - q_pyann + pi, 2*pi) - pi), [], 'all');
    pos = zeros(N,1); rot = zeros(N,1);
    for i = 1:N
        T = puma_fk(q_ann(i,:), P);
        pos(i) = norm(T(1:3,4) - T_all(1:3,4,i));
        Re = T(1:3,1:3)' * T_all(1:3,1:3,i);
        rot(i) = acos(min(max((trace(Re)-1)/2,-1),1));
    end
    dq = rad2deg(mod(q_ann - q_true + pi, 2*pi) - pi);
    s = struct('exp', exp, 'max_abs_diff_vs_python_rad', dpy, 'joint_MAE_deg', mean(abs(dq),'all'), ...
        'pos_err_mean_mm', 1e3*mean(pos), 'pos_err_median_mm', 1e3*median(pos), 'pos_err_p95_mm', 1e3*prctile(pos,95), ...
        'rot_err_mean_deg', rad2deg(mean(rot)), 'time_batch_us_per_pose', 1e6*tI/N);
    out.(['ann_' exp]) = s; rows{end+1} = s; %#ok<SAGROW>
    fprintf('ANN %s: |MATLAB-Python| %.2e rad, joint MAE %.3f deg, pos err mean %.2f mm, p95 %.2f mm\n', ...
        exp, dpy, s.joint_MAE_deg, s.pos_err_mean_mm, s.pos_err_p95_mm);
end
if ~exist('results','dir'), mkdir('results'); end
fid = fopen(fullfile('results','matlab_validation.json'), 'w'); fprintf(fid, '%s', jsonencode(out, 'PrettyPrint', true)); fclose(fid);
if ~isempty(rows), writetable(struct2table([rows{:}]), fullfile('results','matlab_comparison.csv')); end
fprintf('Wrote results/matlab_validation.json\n');

function X = annFeatures(T_all, mode)
N = size(T_all,3); X = [];
for i = 1:N
    T = T_all(:,:,i); p = T(1:3,4)'; R = T(1:3,1:3);
    switch mode
        case 'xyz_rpy'
            pitch = atan2(-R(3,1), hypot(R(1,1), R(2,1))); roll = atan2(R(3,2), R(3,3)); yaw = atan2(R(2,1), R(1,1));
            x = [p roll pitch yaw];
        case 'xyz_6d'
            x = [p R(:,1)' R(:,2)'];
        case 'xyz_rot'
            x = [p reshape(R',1,9)];
    end
    if isempty(X), X = zeros(N, numel(x)); end
    X(i,:) = x;
end
end
