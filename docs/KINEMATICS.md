# PUMA 560 kinematic model used in NeuroIK

## Conventions
- Standard Denavit–Hartenberg (Craig uses modified DH; we follow Corke's `mdl_puma560`, standard DH).
- SI units: metres and radians. Joint order q1 (waist) … q6 (wrist roll).
- Base frame at the shoulder intersection (no pedestal offset). The tool frame is the wrist centre (d6 = 0).
- Link transform: A_i = Rz(θ_i) · Tz(d_i) · Tx(a_i) · Rx(α_i).

| i | θ_i | d_i (m) | a_i (m) | α_i (rad) | limits (deg) |
|---|-----|---------|---------|-----------|--------------|
| 1 | q1 | 0 | 0 | +π/2 | −160 … 160 |
| 2 | q2 | 0 | 0.4318 | 0 | −45 … 225 |
| 3 | q3 | 0.15005 | 0.0203 | −π/2 | −225 … 45 |
| 4 | q4 | 0.4318 | 0 | +π/2 | −110 … 170 |
| 5 | q5 | 0 | 0 | −π/2 | −100 … 100 |
| 6 | q6 | 0 | 0 | 0 | −266 … 266 (sampled in −180 … 180) |

Source: P. Corke, Robotics Toolbox `mdl_puma560`. Parameters follow Corke & Armstrong-Hélouvry (ICRA 1994).
Reference checks: `fk(qz)` gives p = (0.4521, −0.15005, 0.4318) with R = I, and `fk(qr)` gives p = (0.0203, −0.15005, 0.8636).
Both pass in `tests/test_kinematics.py`.

## Closed-form position kinematics
With x = a2 c2 + a3 c23 − d4 s23 and y = a2 s2 + a3 s23 + d4 c23:

    px = c1 x + d3 s1,   py = s1 x − d3 c1,   pz = y

## Analytical IK (8 branches)
1. **q1.** From s1 px − c1 py = d3: q1 = φ + asin(d3/r) (shoulder = +1) or φ + π − asin(d3/r) (shoulder = −1), where φ = atan2(py, px) and r = √(px² + py²).
2. **q3.** Let x = c1 px + s1 py and y = pz. Then a3 c3 − d4 s3 = K = (x² + y² − a2² − a3² − d4²)/(2 a2). This gives q3 = −β ± acos(K/L), with L = √(a3² + d4²) and β = atan2(d4, a3). Elbow = sign of the ± root.
3. **q2.** q2 = atan2(y, x) − atan2(v, u), where u = a2 + a3 c3 − d4 s3 and v = a3 s3 + d4 c3.
4. **Wrist.** R36 = R03ᵀ R = Rz(q4) Ry(−q5) Rz(q6), a ZYZ Euler decomposition with q5 negated. Wrist = sign of q5.
   - At the wrist singularity (sin q5 ≈ 0) only q4 + q6 is defined. We set q4 = 0.
5. **Joint limits.** Each angle is shifted by multiples of 2π into the joint range; the value closest to zero is chosen.

Each branch is labelled from q in closed form by `puma560.branch_labels`:
- shoulder = sign(x)
- elbow = sign(sin(q3 + β))
- wrist = sign(q5)

Inside one branch, with every joint range under 360°, the in-limit IK solution is unique. That makes pose → joints a function a regression network can learn.

## Numerical IK
Levenberg–Marquardt / damped least squares on the 6-D pose error e = [p_d − p ; log(R_d Rᵀ)], using the geometric Jacobian in the base frame.
- **Damping.** λ adapts per sample: halved on an accepted step, multiplied by 4 on a rejected one.
- **Step size.** Capped at 0.5 rad.
- **Joint limits.** Enforced by clamping.
- **Convergence.** Position error < 1 µm and rotation error < 1 µrad.
