Model: E5_xyz_6d_sincos_1M_w512

| Task | N | ANN pos mean (mm) | ANN pos max (mm) | ANN rot mean (deg) | ANN max joint step (deg) | Analytical max joint step (deg) | Hybrid pos max (mm) | Hybrid success |
|---|---|---|---|---|---|---|---|---|
| p2p_line | 200 | 6.71 | 20.77 | 2.45 | 1.08 | 0.46 | 2.93e-04 | 1.000 |
| circle_r10cm | 300 | 13.47 | 28.40 | 2.66 | 0.44 | 0.24 | 9.51e-04 | 1.000 |
| figure8_tilting | 400 | 13.27 | 28.87 | 2.61 | 1.59 | 0.50 | 9.26e-04 | 1.000 |

Point-to-point, 200 random in-branch goals: ANN final pos error mean 8.00 mm (max 36.10); hybrid max 9.76e-04 mm, success 1.000.
