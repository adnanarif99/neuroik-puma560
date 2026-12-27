function [Q, valid] = puma_ik_analytical(T, P)
%PUMA_IK_ANALYTICAL All 8 closed-form solutions. Q: 8x6, valid: 8x1 logical.
% Branch order: (shoulder, elbow, wrist) in {+1,-1}^3, same as the Python code.
if nargin < 2, P = puma560_params(); end
a2 = P.a(2); a3 = P.a(3); d3 = P.d(3); d4 = P.d(4); beta = atan2(d4, a3);
R = T(1:3,1:3); px = T(1,4); py = T(2,4); pz = T(3,4);
br = [1 1 1; 1 1 -1; 1 -1 1; 1 -1 -1; -1 1 1; -1 1 -1; -1 -1 1; -1 -1 -1];
Q = zeros(8,6); valid = false(8,1);
for k = 1:8
    s = br(k,1); e = br(k,2); w = br(k,3); ok = true;
    r = hypot(px, py); if r < d3, ok = false; end
    asn = asin(min(max(d3/max(r,1e-12), -1), 1)); phi = atan2(py, px);
    if s > 0, q1 = phi + asn; else, q1 = phi + pi - asn; end
    x = cos(q1)*px + sin(q1)*py; y = pz;
    K = (x^2 + y^2 - a2^2 - a3^2 - d4^2) / (2*a2); c = K / hypot(a3, d4);
    if abs(c) > 1 + 1e-12, ok = false; end
    acs = acos(min(max(c,-1),1));
    q3 = -beta + e*acs;
    u = a2 + a3*cos(q3) - d4*sin(q3); v = a3*sin(q3) + d4*cos(q3);
    q2 = atan2(y, x) - atan2(v, u);
    [~, F] = puma_fk([q1 q2 q3 0 0 0], P);
    R36 = F(1:3,1:3,4)' * R;
    sb = hypot(R36(1,3), R36(2,3)); ww = -w;
    b = atan2(ww*sb, R36(3,3));
    if sb < 1e-9
        q4 = 0; q6 = atan2(R36(2,1), R36(1,1));
    else
        q4 = atan2(ww*R36(2,3), ww*R36(1,3)); q6 = atan2(ww*R36(3,2), -ww*R36(3,1));
    end
    q = wrapToPiLocal([q1 q2 q3 q4 -b q6]);
    for j = 1:6   % shift into joint limits, preferring the value closest to zero
        best = NaN;
        for m = [0 -1 1]
            cand = q(j) + 2*pi*m;
            if cand >= P.qlim(j,1)-1e-9 && cand <= P.qlim(j,2)+1e-9 && (isnan(best) || abs(cand) < abs(best))
                best = cand;
            end
        end
        if isnan(best), ok = false; else, q(j) = best; end
    end
    Q(k,:) = q; valid(k) = ok;
end
end

function y = wrapToPiLocal(x)
y = mod(x + pi, 2*pi) - pi;
end
