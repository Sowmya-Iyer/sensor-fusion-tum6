# Python implementation

| File | Contents |
|---|---|
| `geometry.py` | SO(3) exp/log, right Jacobians, quaternion helpers |
| `eskf.py` | Error-state Kalman filter with a cloned pose. Relative VO updates, absolute pose updates, gate, Huber, NIS/NEES |
| `fgo.py` | Fixed-lag smoother: IMU preintegration, IMU / bias / relative-pose / absolute-pose factors with analytic Jacobians, Gauss-Newton, Schur-complement marginalisation |
| `tumvi.py` | TUM-VI loader: stereo rectification, SGBM depth, IMU, mocap ground truth, camera-IMU extrinsics |
| `vo_icp.py` | Frame-to-frame RGB-D ICP odometry (OpenCV contrib) and source-frame bookkeeping |
| `frontend.py` | Runs depth + VO once over the sequence and caches it (`frontend.pkl`) |
| `replay.py` | VO-only baseline, ESKF variants (gate, Huber, adaptive R, latency rollback) and ESKF vs factor graph |
| `simulate.py` | Monte-Carlo consistency test (NEES / NIS) and ESKF vs FGO on simulated data |
| `metrics.py` | ATE (Umeyama SE(3) alignment), RPE, rotation error |
| `test_jacobians.py` | Analytic vs numeric factor Jacobians |
| `export_vo_csv.py` | Writes the VO and the seeded fix streams to CSV for the C++ replay |

## Setup

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download `dataset-room1_512_16.tar` (1.7 GB) from the
[TUM-VI page](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset) and extract it.

## Run

```bash
DS=/path/to/dataset-room1_512_16
OUT=/path/to/cache

python test_jacobians.py                 # < 1 s
python simulate.py eskf 10 60            # ESKF NEES/NIS Monte Carlo
python simulate.py fgo 3 60              # ESKF vs factor graph on simulated data
python frontend.py $DS $OUT              # depth + ICP VO, cached (~15 min, once)
python replay.py $DS $OUT eskf           # ESKF table (~3 min)
python replay.py $DS $OUT fgo            # ESKF vs FGO table (~30 min: the Python smoother is not optimised)
python replay.py $DS $OUT sweep          # VO / IMU noise sweep
python export_vo_csv.py $DS $OUT         # inputs for cpp_implementation
```

Use `python -I` if the dataset or cache directory is your working directory.

Timing on a laptop CPU: the ESKF takes 3–4 ms per frame and the Python smoother 230–450 ms per keyframe. Most
of the smoother's time goes on dense Hessian assembly in NumPy, which the C++ port removes.
