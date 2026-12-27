function [q, ok, it] = puma_ik_lm(Tdes, q0, P, maxIter, tol)
%PUMA_IK_LM Levenberg-Marquardt IK (adaptive damping, joint-limit clamping).
if nargin < 3, P = puma560_params(); end
if nargin < 4, maxIter = 200; end
if nargin < 5, tol = 1e-6; end
q = min(max(q0(:)', P.qlim(:,1)'), P.qlim(:,2)'); lam = 0.01;
e = poseErr(Tdes, puma_fk(q, P)); it = 0;
while it < maxIter && (norm(e(1:3)) >= tol || norm(e(4:6)) >= tol)
    J = puma_jacobian(q, P);
    dq = (J' / (J*J' + lam^2*eye(6)) * e)';
    if norm(dq) > 0.5, dq = dq * 0.5 / norm(dq); end
    qn = min(max(q + dq, P.qlim(:,1)'), P.qlim(:,2)');
    en = poseErr(Tdes, puma_fk(qn, P)); it = it + 1;
    if sum(en.^2) < sum(e.^2), q = qn; e = en; lam = max(lam/2, 1e-6); else, lam = min(lam*4, 1e3); end
end
ok = norm(e(1:3)) < 10*tol && norm(e(4:6)) < 10*tol;
end

function e = poseErr(Td, T)
dp = Td(1:3,4) - T(1:3,4);
Re = Td(1:3,1:3) * T(1:3,1:3)';
ang = acos(min(max((trace(Re)-1)/2, -1), 1));
v = [Re(3,2)-Re(2,3); Re(1,3)-Re(3,1); Re(2,1)-Re(1,2)];
if ang < 1e-6
    w = 0.5*v;
elseif ang > pi - 1e-4
    B = (Re + eye(3))/2; [~, i] = max(diag(B)); ax = B(:,i)/sqrt(B(i,i)); w = ang*ax;
else
    w = ang/(2*sin(ang)) * v;
end
e = [dp; w];
end
