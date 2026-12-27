function [T, F] = puma_fk(q, P)
%PUMA_FK Forward kinematics, standard DH. q: 1x6 (rad). T: 4x4, F: 4x4x7 frames.
if nargin < 2, P = puma560_params(); end
T = eye(4); F = zeros(4,4,7); F(:,:,1) = T;
for i = 1:6
    ct = cos(q(i)); st = sin(q(i)); ca = cos(P.alpha(i)); sa = sin(P.alpha(i));
    A = [ct, -st*ca,  st*sa, P.a(i)*ct;
         st,  ct*ca, -ct*sa, P.a(i)*st;
         0,   sa,     ca,    P.d(i);
         0,   0,      0,     1];
    T = T * A; F(:,:,i+1) = T;
end
end
