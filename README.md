# NeuroIK: Deep-Learning Inverse Kinematics of a 6-DOF PUMA 560

[![Tests](https://github.com/adnanarif99/neuroik-puma560/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/adnanarif99/neuroik-puma560/actions/workflows/tests.yml)

A neural network that maps a desired end-effector pose to the six joint angles of a PUMA 560, compared against closed-form and numerical inverse kinematics, cross-checked in MATLAB, and executed in ROS 2 and Gazebo.

![Circle tracking with ANN inverse kinematics](results/figures/anim_circle_r10cm.gif)

**Main finding:** the best network alone reaches 7.77 mm mean position error. Using its output to start a Levenberg–Marquardt solver brings the mean error to about 0.001 mm, with 99.96% success and a median of 2 iterations.

> **Scope.** This M.Tech Fundamentals of Robotics project is a *methodological* reproduction of Wagaa, Kallel & Mellouli (2023), *Analytical and deep learning approaches for solving the inverse kinematic problem of a high degrees of freedom robotic arm*, EAAI 123, 106301 ([doi:10.1016/j.engappai.2023.106301](https://doi.org/10.1016/j.engappai.2023.106301)). The paper's full text was not available, so its dataset, hyper-parameters and metrics are not copied, and the results are not directly comparable with the paper's. The design choices here are the project's own.

## Repository layout
```
neuroik/            Python package: puma560 (FK, Jacobian, branch labels), ik_analytical, ik_numerical,
                    rotations, data (sampling/features), model (IKNet MLP), trajectory
scripts/            numbered pipeline stages (00 … 08)
tests/              test_kinematics.py — kinematic model validation (plain Python)
configs/default.yaml  all hyper-parameters and seeds
data/               generated datasets (.npz) + metadata/sha256 (.json) + split indices
models/             trained networks (*.pt, self-contained normalisation)
logs/               training curves (CSV), stdout logs, environment.json
results/tables/     evaluation tables (JSON/CSV/Markdown)
results/figures/    plots and GIF animations
results/trajectories/  per-waypoint trajectory-tracking CSVs
matlab/             MATLAB cross-validation (base MATLAB only)
docs/KINEMATICS.md  DH table and IK derivation
ros2_ws/            ROS 2 package neuroik_puma560 (ann_ik_node, demo_tasks, launch, URDF, world)
docker/             Dockerfile for ROS 2 Jazzy + Gazebo Harmonic (headless)
results/gazebo/     Gazebo runs: run_ann (pure ANN), run_hybrid (ANN + LM)
```

## Installation (CPU only)
Tested with Python 3.11.14 on macOS arm64 (Apple M4 Pro). No GPU is needed.
```bash
cd NeuroIK_PUMA560
```
```bash
python3 -m venv .venv && source .venv/bin/activate
```
```bash
pip install -r requirements.txt
```
`requirements.txt` pins the versions the results were produced with. On Linux, install the CPU wheel of torch from `https://download.pytorch.org/whl/cpu`.

## Running the pipeline (from the repository root)
1. Record the environment:
   ```bash
   python3 scripts/00_env_report.py
   ```
2. Validate the kinematic model (FK references, Jacobian, 8-branch analytical IK, LM IK) and the data encoding:
   ```bash
   python3 tests/test_kinematics.py
   ```
   ```bash
   python3 tests/test_data.py
   ```
3. Generate the datasets. This builds 250k in-branch samples, 250k all-branch samples, a 1M in-branch set that extends the 250k set, and the MATLAB test subset:
   ```bash
   python3 scripts/02_generate_dataset.py
   ```
4. Train the ANN experiments on CPU. E0–E3 take about 4 min each; E4 about 14 min and E5 about 24 min:
   ```bash
   for e in E0_allbranches_xyz_rpy_angle E1_xyz_rpy_angle E2_xyz_6d_angle E3_xyz_6d_sincos; do python3 scripts/03_train_ann.py --exp $e --threads 2 > logs/${e}_train.log 2>&1 & done; wait
   ```
   ```bash
   for e in E4_xyz_6d_sincos_1M E5_xyz_6d_sincos_1M_w512; do python3 scripts/03_train_ann.py --exp $e --threads 4 > logs/${e}_train.log 2>&1 & done; wait
   ```
5. Evaluate the ANNs against analytical IK, numerical LM IK and the hybrid ANN+LM:
   ```bash
   python3 scripts/04_evaluate.py
   ```
6. Export the weights and predictions for MATLAB, then run the MATLAB cross-validation:
   ```bash
   python3 scripts/05_export_for_matlab.py
   ```
   ```bash
   matlab -batch "cd matlab; run_validation"
   ```
7. Run point-to-point reaching and Cartesian trajectory tracking. It uses the best ANN by default and produces figures and GIFs:
   ```bash
   python3 scripts/06_trajectories.py
   ```
8. Generate the URDF and verify it against the DH FK:
   ```bash
   python3 scripts/07_make_urdf.py
   ```

9. Run ROS 2 + Gazebo in Docker. This needs Docker Desktop running; the image download is about 1 GB.
   ```bash
   docker build -t neuroik-ros:jazzy docker/
   ```
   Run the pure-ANN benchmark (headless Gazebo, 5 tasks, about 1 min). It analyses the run automatically:
   ```bash
   scripts/run_gazebo_demo.sh run_ann false
   ```
   Run the hybrid ANN + LM refinement:
   ```bash
   scripts/run_gazebo_demo.sh run_hybrid true
   ```
   To launch the simulation alone, run this inside the container:
   ```bash
   ros2 launch neuroik_puma560 gazebo_neuroik.launch.py refine:=false
   ```
   In that case, send goals on `/neuroik/target_pose` (PoseStamped) or `/neuroik/cartesian_path` (PoseArray, 0.02 s spacing).

   On macOS, the first container that mounts `~/Documents` triggers a privacy prompt. Click **Allow**; until you do, containers hang at start.

Seeds are fixed in `configs/default.yaml` (`seed: 42`). Dataset SHA-256 hashes are stored in `data/*.json`.

## Experiments
| ID | Input | Output | Data | Role |
|----|-------|--------|------|------|
| E0 | xyz + RPY | 6 angles | all 8 IK branches | ablation: shows that the multi-valued IK cannot be regressed |
| E1 | xyz + RPY | 6 angles | one branch | paper-style ANN (pose → joint angles) |
| E2 | xyz + 6D rotation | 6 angles | one branch | extension: continuous rotation input |
| E3 | xyz + 6D rotation | sin/cos of 6 angles | one branch | extension: continuous angle output |
| E4 | as E3 | as E3 | one branch, 1M samples | extension: 4× data |
| E5 | as E3 | as E3 | one branch, 1M samples | extension: 4× data with 4 × 512 layers |
| Hybrid | best ANN seed + LM refinement | — | one branch | extension |

The network is an MLP with layers 4 × 256 (4 × 512 for E5) and tanh activation, trained with Adam (lr 1e-3) and ReduceLROnPlateau. The loss is MSE on standardised targets, with early stopping on validation loss. Data are split 70/15/15.

## Headline results
Verified on 37,500 held-out poses; full tables are in `results/tables/`.

| | Pos err mean (mm) | Rot err mean (deg) | Joint MAE (deg) |
|---|---|---|---|
| Paper-style ANN (E1) | 22.7 | 17.1 | 5.01 |
| Best ANN (E5) | 7.77 | 2.63 | 1.16 |
| Hybrid E5 + LM (99.96% success, median 2 iterations) | 0.001 | 1e-5 | 0.054 |
| Analytical | 2e-13 | 2e-7 | 7e-14 |

Gazebo (pure ANN E5, executed by ros2_control): the executed tool error is 6.6–13.8 mm mean on the line, circle and figure-8, and 1.9–2.3 mm on the two reach goals. Controller tracking adds only about 0.1° of joint error. MATLAB independently reproduces the FK, the analytical IK, the LM results and all ANN predictions (≤ 1.1e-4 rad).

## Limitations
- The network covers one of the eight IK branches. Trained on all branches (E0) it fails, with a 715 mm mean error, because the mapping is multi-valued.
- The closed-form solution is exact for this robot, so the network is a study of learned IK rather than a replacement for it.
- Gazebo uses approximate link masses and inertias, and a position-controlled trajectory controller.
- The large `.npz` datasets are not stored here. Step 3 regenerates them, and `data/*.json` holds their SHA-256 hashes.

## Licence
[MIT](LICENSE)
