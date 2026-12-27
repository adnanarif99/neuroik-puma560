function P = puma560_params()
%PUMA560_PARAMS Standard-DH PUMA 560 (Corke mdl_puma560). Units: m, rad.
P.a     = [0, 0.4318, 0.0203, 0, 0, 0];
P.d     = [0, 0, 0.15005, 0.4318, 0, 0];
P.alpha = [pi/2, 0, -pi/2, pi/2, -pi/2, 0];
P.qlim  = deg2rad([-160 160; -45 225; -225 45; -110 170; -100 100; -266 266]);
P.qn    = [0, pi/4, -pi, 0, pi/4, 0];
end
