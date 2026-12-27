function J = puma_jacobian(q, P)
%PUMA_JACOBIAN Geometric Jacobian [v; w] in the base frame.
if nargin < 2, P = puma560_params(); end
[~, F] = puma_fk(q, P); on = F(1:3,4,7); J = zeros(6,6);
for i = 1:6
    z = F(1:3,3,i); o = F(1:3,4,i);
    J(1:3,i) = cross(z, on - o); J(4:6,i) = z;
end
end
