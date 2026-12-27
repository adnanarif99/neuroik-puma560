function demo_animation(record)
%DEMO_ANIMATION Live side-by-side PUMA 560 animation in MATLAB:
%   LEFT  = closed-form analytical IK (training branch: shoulder +1, elbow -1, wrist +1)
%   RIGHT = pure ANN E5 (exported weights, no refinement)
%
%   cd matlab; demo_animation          % live, in a figure window (about 40 s)
%   cd matlab; demo_animation(true)    % also records results/matlab_demo.mp4
%
% Part 1: four held-out test poses, picked automatically at the 10th, 50th, 90th and
%         99th percentile of the E5 position error on the 5,000-pose test subset.
% Part 2: a horizontal circle (r = 8 cm, 120 waypoints, fixed orientation) solved
%         waypoint by waypoint by both methods.
% Both arms start from the same pose (Corke qn) and move in joint space; this is a
% kinematic visualisation, not a physics simulation. Base MATLAB only. It uses the
% same puma_fk / puma_ik_analytical / ann_forward code that run_validation.m checks.
% Writes results/matlab_demo_results.csv with every number shown on screen.
if nargin < 1, record = false; end
P = puma560_params(); BR = 3;   % row 3 of the branch table = (+1, -1, +1)
W = jsondecode(fileread(fullfile('data', 'ann_weights_E5_xyz_6d_sincos_1M_w512.json')));
D = readmatrix(fullfile('data', 'test_subset.csv'), 'NumHeaderLines', 1);
N = size(D, 1); q_true = D(:, 2:7);

% ---------- E5 error over the subset, targets at fixed percentiles (not hand-picked)
T_all = zeros(4, 4, N);
for i = 1:N, T_all(:, :, i) = puma_fk(q_true(i, :), P); end
Qann = annIK(T_all, W); err = zeros(N, 1);
for i = 1:N, T = puma_fk(Qann(i, :), P); err(i) = 1e3 * norm(T(1:3, 4) - T_all(1:3, 4, i)); end
pct = [10 50 90 99]; rows = zeros(size(pct));
for k = 1:numel(pct)
    [~, order] = sort(abs(err - prctile(err, pct(k))));
    for c = order'
        [~, v] = puma_ik_analytical(T_all(:, :, c), P);
        if v(BR), rows(k) = c; break; end
    end
end

% ---------- single-query timing on this machine (median of 300 repeats)
Tq = T_all(:, :, rows(2)); nrep = 300; t = zeros(nrep, 1);
for r = 1:nrep, tic; puma_ik_analytical(Tq, P); t(r) = toc; end; tAna = 1e6 * median(t);
for r = 1:nrep, tic; annIK(Tq, W); t(r) = toc; end; tAnn = 1e6 * median(t);

% ---------- circle: centre at a median-error test pose, all waypoints on the branch, away from wrist singularity
[~, order] = sort(abs(err - median(err))); nW = 120; rad = 0.08;
th = linspace(0, 2*pi, nW + 1); th(end) = [];
for c = order'
    Tc = T_all(:, :, c); ok = true; Tw = zeros(4, 4, nW); Qa = zeros(nW, 6);
    for j = 1:nW
        Tw(:, :, j) = Tc; Tw(1:3, 4, j) = Tc(1:3, 4) + rad * [cos(th(j)); sin(th(j)); 0];
        [Q, v] = puma_ik_analytical(Tw(:, :, j), P);
        if ~v(BR) || abs(Q(BR, 5)) < 0.2, ok = false; break; end
        Qa(j, :) = Q(BR, :);
    end
    if ok, break; end
end
Qw = annIK(Tw, W);

% ---------- view box that fits every configuration shown (so the arms fill the panels)
Qlist = [P.qn; Qa; Qw];
for k = 1:4
    [Q, ~] = puma_ik_analytical(T_all(:, :, rows(k)), P); Qlist = [Qlist; Q(BR, :); annIK(T_all(:, :, rows(k)), W)]; %#ok<AGROW>
end
B = [inf(3, 1) -inf(3, 1)];
for i = 1:size(Qlist, 1)
    pts = armPoints(Qlist(i, :), P); B = [min(B(:, 1), min(pts, [], 2)) max(B(:, 2), max(pts, [], 2))];
end
B(3, 1) = -0.62; lim = reshape((B + [-0.14 0.14])', 1, []);

% ---------- figure
fig = figure('Color', 'w', 'Position', [40 40 1600 900], 'Name', 'NeuroIK - MATLAB demo', 'NumberTitle', 'off');
annotation(fig, 'textbox', [0.02 0.94 0.96 0.05], 'String', ...
    'NeuroIK  |  PUMA 560 inverse kinematics in MATLAB: analytical IK (left) vs pure ANN E5 (right)', ...
    'FontSize', 20, 'FontWeight', 'bold', 'EdgeColor', 'none', 'Color', [0.11 0.15 0.20], 'HorizontalAlignment', 'center');
sub = annotation(fig, 'textbox', [0.02 0.895 0.96 0.04], 'String', '', 'FontSize', 12.5, ...
    'EdgeColor', 'none', 'Color', [0.36 0.40 0.45], 'HorizontalAlignment', 'center');
cA = [0.18 0.43 0.71]; cN = [0.85 0.44 0.16];
L = scene(fig, [0.02 0.30 0.47 0.53], cA, sprintf('Analytical IK (closed form)  ·  %.0f µs per query', tAna), lim);
R = scene(fig, [0.51 0.30 0.47 0.53], cN, sprintf('Pure ANN E5 (4 × 512 tanh)  ·  %.0f µs per query', tAnn), lim);
ax3 = axes(fig, 'Position', [0.08 0.07 0.86 0.17]); hold(ax3, 'on'); box(ax3, 'on'); grid(ax3, 'on');
set(ax3, 'FontSize', 11);

if record
    if ~exist('results', 'dir'), mkdir('results'); end
    vw = VideoWriter(fullfile('results', 'matlab_demo.mp4'), 'MPEG-4'); vw.FrameRate = 30; vw.Quality = 95; open(vw);
else
    vw = [];
end
frame = @() pushFrame(vw);

% ---------- Part 1: point-to-point reaching
set(sub, 'String', ['Part 1: held-out test poses at the 10th / 50th / 90th / 99th percentile of E5 position error ' ...
    '(5,000-pose test subset). Both arms start from Corke q_n.']);
bA = bar(ax3, 1:4, zeros(4, 2), 'grouped'); bA(1).FaceColor = cA; bA(2).FaceColor = cN;
set(ax3, 'XTick', 1:4, 'XTickLabel', compose('target %d (%dth pct)', (1:4)', pct'), 'XLim', [0.4 4.6]);
ylabel(ax3, 'position error (mm)'); legend(ax3, {'analytical', 'pure ANN'}, 'Location', 'northwest');
ylim(ax3, [0 max(5, 1.25 * max(err(rows)))]); lbl = gobjects(4, 2);
qa = P.qn; qn = P.qn; res = zeros(4, 4);
for k = 1:4
    Td = T_all(:, :, rows(k));
    [Q, ~] = puma_ik_analytical(Td, P); qa1 = unwrapNear(Q(BR, :), qa, P); qn1 = unwrapNear(annIK(Td, W), qn, P);
    setTarget(L, Td); setTarget(R, Td); clearTrail(L); clearTrail(R);
    setInfo(L, sprintf('target %d of 4: moving', k)); setInfo(R, sprintf('target %d of 4: moving', k));
    nMove = 45;
    for f = 1:nMove
        s = smooth01(f / nMove);
        drawArm(L, qa + s * (qa1 - qa), P, true); drawArm(R, qn + s * (qn1 - qn), P, true); frame();
    end
    qa = qa1; qn = qn1;
    [ea, ra] = poseErr(Td, qa, P); [en, rn] = poseErr(Td, qn, P); res(k, :) = [ea ra en rn];
    setInfo(L, sprintf('target %d:  position error %.1e mm,  orientation %.1e deg', k, ea, ra));
    setInfo(R, sprintf('target %d:  position error %.2f mm,  orientation %.2f deg', k, en, rn));
    bA(1).YData(k) = ea; bA(2).YData(k) = en;
    lbl(k, 2) = text(ax3, k + 0.14, en, sprintf('%.2f', en), 'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'bottom', 'FontSize', 11, 'Color', cN * 0.8);
    lbl(k, 1) = text(ax3, k - 0.14, 0, sprintf('%.0e', ea), 'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'bottom', 'FontSize', 10, 'Color', cA);
    for f = 1:35, frame(); end
end

% ---------- Part 2: circle tracking
cla(ax3); legend(ax3, 'off');
set(sub, 'String', sprintf(['Part 2: horizontal circle, r = 8 cm, %d waypoints, fixed orientation, solved waypoint by ' ...
    'waypoint (no smoothing). Dashed red = desired path.'], nW));
setTarget(L, []); setTarget(R, []); setPath(L, Tw); setPath(R, Tw); clearTrail(L); clearTrail(R);
pa = plot(ax3, nan, nan, '-', 'Color', cA, 'LineWidth', 2.2); pn = plot(ax3, nan, nan, '-', 'Color', cN, 'LineWidth', 2.2);
set(ax3, 'XLim', [1 nW], 'XTickMode', 'auto', 'XTickLabelMode', 'auto');
ylabel(ax3, 'position error (mm)'); xlabel(ax3, 'waypoint');
legend(ax3, {'analytical', 'pure ANN'}, 'Location', 'northwest');
q0a = unwrapNear(Qa(1, :), qa, P); q0n = unwrapNear(Qw(1, :), qn, P);
setInfo(L, 'moving to the start of the circle'); setInfo(R, 'moving to the start of the circle');
for f = 1:30
    s = smooth01(f / 30); drawArm(L, qa + s * (q0a - qa), P, false); drawArm(R, qn + s * (q0n - qn), P, false); frame();
end
qa = q0a; qn = q0n; clearTrail(L); clearTrail(R); eA = nan(nW, 1); eN = nan(nW, 1);
for j = 1:nW
    qa = unwrapNear(Qa(j, :), qa, P); qn = unwrapNear(Qw(j, :), qn, P);
    drawArm(L, qa, P, true); drawArm(R, qn, P, true);
    eA(j) = poseErr(Tw(:, :, j), qa, P); eN(j) = poseErr(Tw(:, :, j), qn, P);
    set(pa, 'XData', 1:j, 'YData', eA(1:j)); set(pn, 'XData', 1:j, 'YData', eN(1:j));
    ylim(ax3, [0 max(5, 1.15 * max(eN(1:j)))]);
    setInfo(L, sprintf('waypoint %3d/%d:  error %.1e mm  (max so far %.1e)', j, nW, eA(j), max(eA(1:j))));
    setInfo(R, sprintf('waypoint %3d/%d:  error %.2f mm  (mean %.2f, max %.2f)', j, nW, eN(j), mean(eN(1:j)), max(eN(1:j))));
    frame();
end
set(sub, 'String', sprintf(['Circle: analytical max %.1e mm  |  pure ANN mean %.2f mm, max %.2f mm.  ' ...
    'The ANN is close but not exact; the hybrid (ANN + LM) closes this gap.'], max(eA), mean(eN), max(eN)));
for f = 1:75, frame(); end
if record, close(vw); fprintf('Wrote results/matlab_demo.mp4\n'); end

% ---------- numbers shown on screen
if ~exist('results', 'dir'), mkdir('results'); end
name = [compose('target_%d_p%d_row%d', (1:4)', pct', rows'); {'circle_mean'; 'circle_max'}];
tbl = table(name, [res(:, 1); mean(eA); max(eA)], [res(:, 2); nan; nan], [res(:, 3); mean(eN); max(eN)], ...
    [res(:, 4); nan; nan], 'VariableNames', {'case', 'analytical_pos_mm', 'analytical_rot_deg', 'ann_pos_mm', 'ann_rot_deg'});
writetable(tbl, fullfile('results', 'matlab_demo_results.csv'));
disp(tbl);
fprintf('Single query on this machine: analytical (all 8 solutions) %.1f us, ANN E5 %.1f us\n', tAna, tAnn);
fprintf('Wrote results/matlab_demo_results.csv\n');
end

% ======================================================================= helpers
function q = annIK(T, W)
n = size(T, 3); X = zeros(n, 9);
for i = 1:n, X(i, :) = [T(1:3, 4, i)' T(1:3, 1, i)' T(1:3, 2, i)']; end   % xyz_6d input
Y = ann_forward(X, W); q = atan2(Y(:, 1:6), Y(:, 7:12));                  % sincos output
end

function q = unwrapNear(q, qref, P)
% Pick q + 2*pi*m (same FK, so same error) inside the joint limits and nearest the current
% configuration, so the animation does not spin a joint the long way round.
for j = 1:6
    c = q(j) + 2*pi*(-1:1); inl = c >= P.qlim(j, 1) - 1e-9 & c <= P.qlim(j, 2) + 1e-9;
    if any(inl), c = c(inl); end
    [~, m] = min(abs(c - qref(j))); q(j) = c(m);
end
end

function [ep, er] = poseErr(Td, q, P)
T = puma_fk(q, P); ep = 1e3 * norm(Td(1:3, 4) - T(1:3, 4));
er = rad2deg(acos(min(max((trace(Td(1:3, 1:3)' * T(1:3, 1:3)) - 1) / 2, -1), 1)));
end

function s = smooth01(x), s = x.^2 .* (3 - 2*x); end

function pushFrame(vw)
drawnow;
if isempty(vw), pause(1/30); else, writeVideo(vw, getframe(gcf)); end
end

function S = scene(fig, pos, col, ttl, lim)
S.ax = axes(fig, 'Position', pos); ax = S.ax; hold(ax, 'on');
axis(ax, 'equal'); axis(ax, lim); axis(ax, 'off'); view(ax, 200, 22); ax.Clipping = 'off';
th = linspace(0, 2*pi, 80);
plot3(ax, 0.22*cos(th), 0.22*sin(th), -0.62*ones(size(th)), 'Color', [0.6 0.64 0.68], 'LineWidth', 1.2);
plot3(ax, [0 0], [0 0], [-0.62 0], 'Color', [0.42 0.46 0.5], 'LineWidth', 16);
S.trail = plot3(ax, nan, nan, nan, '-', 'Color', [col 0.55], 'LineWidth', 1.8);
S.path = plot3(ax, nan, nan, nan, '--', 'Color', [0.78 0.16 0.16], 'LineWidth', 1.6);
S.arm = plot3(ax, nan, nan, nan, '-', 'Color', col, 'LineWidth', 9);
S.jnt = plot3(ax, nan, nan, nan, 'o', 'MarkerSize', 10, 'MarkerFaceColor', [0.11 0.15 0.2], 'MarkerEdgeColor', 'w', 'LineWidth', 1.2);
S.tgt = plot3(ax, nan, nan, nan, 'p', 'MarkerSize', 20, 'MarkerFaceColor', [0.78 0.16 0.16], 'MarkerEdgeColor', 'w');
cols = [0.84 0.15 0.16; 0.17 0.63 0.17; 0.12 0.47 0.71];
for k = 1:3
    S.tool(k) = plot3(ax, nan, nan, nan, '-', 'Color', cols(k, :), 'LineWidth', 2.5);
    S.tgtax(k) = plot3(ax, nan, nan, nan, ':', 'Color', cols(k, :), 'LineWidth', 2);
end
S.tx = []; S.ty = []; S.tz = [];
annotation(fig, 'textbox', [pos(1) pos(2) + pos(4) + 0.005 pos(3) 0.045], 'String', ttl, 'FontSize', 16, ...
    'FontWeight', 'bold', 'Color', col * 0.85, 'EdgeColor', 'none', 'HorizontalAlignment', 'center');
S.info = annotation(fig, 'textbox', [pos(1) pos(2) - 0.045 pos(3) 0.04], 'String', '', 'FontSize', 13, ...
    'EdgeColor', 'none', 'HorizontalAlignment', 'center', 'Color', [0.11 0.15 0.2], 'FontName', 'Menlo');
setappdata(ax, 'trail', zeros(3, 0));
end

function [pts, Te] = armPoints(q, P)
% base, shoulder, shoulder offset (d3), elbow, wrist centre, tool point
[Te, F] = puma_fk(q, P); o = squeeze(F(1:3, 4, :));
mid = o(:, 3) + P.d(3) * F(1:3, 3, 3);
pts = [o(:, 1) o(:, 3) mid o(:, 4) o(:, 5) o(:, 7)];
end

function drawArm(S, q, P, trail)
[pts, Te] = armPoints(q, P);
set(S.arm, 'XData', pts(1, :), 'YData', pts(2, :), 'ZData', pts(3, :));
set(S.jnt, 'XData', pts(1, [1 2 4 6]), 'YData', pts(2, [1 2 4 6]), 'ZData', pts(3, [1 2 4 6]));
for k = 1:3
    e = Te(1:3, 4) + 0.12 * Te(1:3, k);
    set(S.tool(k), 'XData', [Te(1, 4) e(1)], 'YData', [Te(2, 4) e(2)], 'ZData', [Te(3, 4) e(3)]);
end
if trail
    tr = [getappdata(S.ax, 'trail') Te(1:3, 4)]; setappdata(S.ax, 'trail', tr);
    set(S.trail, 'XData', tr(1, :), 'YData', tr(2, :), 'ZData', tr(3, :));
end
end

function clearTrail(S)
setappdata(S.ax, 'trail', zeros(3, 0)); set(S.trail, 'XData', nan, 'YData', nan, 'ZData', nan);
end

function setTarget(S, Td)
if isempty(Td)
    set(S.tgt, 'XData', nan, 'YData', nan, 'ZData', nan);
    for k = 1:3, set(S.tgtax(k), 'XData', nan, 'YData', nan, 'ZData', nan); end
    return
end
p = Td(1:3, 4); set(S.tgt, 'XData', p(1), 'YData', p(2), 'ZData', p(3));
for k = 1:3
    e = p + 0.16 * Td(1:3, k); set(S.tgtax(k), 'XData', [p(1) e(1)], 'YData', [p(2) e(2)], 'ZData', [p(3) e(3)]);
end
end

function setPath(S, Tw)
p = squeeze(Tw(1:3, 4, :)); p = [p p(:, 1)];
set(S.path, 'XData', p(1, :), 'YData', p(2, :), 'ZData', p(3, :));
end

function setInfo(S, s), set(S.info, 'String', s); end
