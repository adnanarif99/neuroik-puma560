| Method | N | Joint MAE (deg) | Joint RMSE (deg) | R2 | Pos err mean (mm) | Pos err p95 (mm) | Rot err mean (deg) | Success | Batch time (us/pose) | Single-query (us) |
|---|---|---|---|---|---|---|---|---|---|---|
| ANN E1_xyz_rpy_angle | 37500 | 5.01 | 13.9 | 0.978 | 22.7 | 48.4 | 17.1 | - | 0.949 | 27.9 |
| ANN E2_xyz_6d_angle | 37500 | 4.39 | 12.2 | 0.983 | 22.6 | 45.9 | 14.1 | - | 0.892 | 28.1 |
| ANN E3_xyz_6d_sincos | 37500 | 2 | 6.13 | 0.995 | 12.2 | 25.1 | 4.38 | - | 0.874 | 28 |
| ANN E4_xyz_6d_sincos_1M | 37500 | 1.32 | 4.25 | 0.997 | 9.62 | 20 | 3.03 | - | 0.872 | 28.5 |
| ANN E5_xyz_6d_sincos_1M_w512 | 37500 | 1.16 | 4.34 | 0.997 | 7.77 | 16.1 | 2.63 | - | 2.03 | 37.6 |
| Analytical (closed form, same branch) | 37500 | 7.28e-14 | 1.68e-12 | 1 | 1.94e-13 | 3.95e-13 | 2.49e-07 | - | 0.683 | 126 |
| Numerical LM (seed q_n) | 5000 | 12.9 | 40.1 | 0.625 | 27.8 | 214 | 0.387 | 0.885 | 63.3 | 2.19e+03 |
| Hybrid ANN(E5_xyz_6d_sincos_1M_w512) + LM | 5000 | 0.0539 | 2.99 | 0.999 | 0.00103 | 0.000657 | 1.32e-05 | 1 | 18.6 | 489 |
| ANN E0_allbranches_xyz_rpy_angle (all-branch test set) | 37500 | 64.2 | 76.5 | 0.137 | 715 | 1.45e+03 | 113 | - | 0.976 | n/a |
