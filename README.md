# Sensor fusion on TUM-VI: ESKF and fixed-lag factor graph

IMU + visual odometry (+ optional absolute pose fixes) fusion on the
[TUM-VI](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset) `room1_512_16` sequence, with two back ends:

| | Error-state Kalman filter (ESKF) | Fixed-lag factor graph (FGO) |
|---|---|---|
| State | p, v, R, b_a, b_g + 1 cloned pose (21 error states) | window of 10 keyframes, each p, v, R, b_a, b_g |
| IMU | sample-by-sample propagation (200 Hz) | on-manifold preintegration with bias Jacobians |
| VO | **relative** pose between the clone and now (stochastic cloning) | relative-pose factor between keyframes |
| Absolute fixes | 6-DoF pose update; delayed fixes via snapshot rollback + replay | absolute-pose factor attached to the capture keyframe |
| Robustness | chi-square gate, Huber (noise inflation), adaptive VO noise | Huber IRLS weights |
| Solver | Joseph-form update | Gauss-Newton (3 it.), analytic Jacobians, Schur-complement marginalisation |

```
python_implementation/   reference implementation + TUM-VI replay, simulation, Jacobian tests
cpp_implementation/      C++17 / Eigen port of both back ends + TUM-VI replay, simulation, tests
                         (reproduces every Python number; ESKF 0.04 ms/frame, smoother 3-12 ms/keyframe)
```

## Pipeline

1. **Depth**: TUM-VI has no depth sensor. The fisheye stereo pair is rectified to a pinhole model (f = 160 px)
   and depth comes from OpenCV SGBM.
2. **VO**: frame-to-frame RGB-D ICP (`cv2.rgbd.RgbdICPOdometry`), expressed in the IMU frame through the
   camera-IMU extrinsics.
3. **Fusion**: ESKF or fixed-lag smoother with the 200 Hz IMU, using the noise densities from the dataset's
   `imu_config.yaml`.
4. **Absolute fixes (optional)**: these are **synthetic**. Each fix is the motion-capture pose plus N(0, 5 cm)
   position noise and N(0, 2°) rotation noise. The noise is seeded, so every method sees the same fix stream.
   The fixes stand in for an external localiser such as map matching, fiducials or UWB.
5. **Evaluation**: against the motion-capture ground truth. The metrics are ATE after SE(3) alignment, the
   unaligned ATE (uATE) and rotation error, RPE over 1 s, NIS and NEES.

## Results (room1_512_16, 2,821 frames, 141 s)

ESKF variants (Python; the full list is in `python_implementation/replay.py eskf`).

| Configuration | ATE [m] | RPE 1 s [m / °] | uATE [m] | urot [°] |
|---|---|---|---|---|
| VO only (ICP, dead reckoning) | 0.717 | 0.198 / 11.5 | 1.631 | 92.2 |
| ESKF, VO + IMU | 0.733 | 0.166 / 1.4 | 1.126 | 7.1 |
| ESKF + Huber, VO + IMU | 0.331 | 0.052 / 1.0 | 0.454 | 4.1 |
| ESKF, abs every 2 s | 0.127 | 0.100 / 0.9 | 0.129 | 1.5 |
| ESKF, abs every 5 s | 0.227 | 0.160 / 0.9 | 0.230 | 2.1 |
| ESKF + Huber, abs every 5 s | 0.131 | 0.082 / 0.9 | 0.139 | 2.5 |
| ESKF + Huber + adaptive R, abs every 2 s | **0.067** | 0.033 / 0.9 | 0.096 | 1.7 |
| ESKF + H + A, abs 5 s, 1.0 s latency, applied naively | 0.200 | 0.062 / 1.3 | 0.412 | 17.9 |
| ESKF + H + A, abs 5 s, 1.0 s latency, **rollback** | 0.079 | 0.037 / 0.9 | 0.127 | 2.6 |

ESKF + Huber vs the fixed-lag factor graph (Python, both evaluated at the same keyframe timestamps):

| Fixes | ESKF + Huber ATE | FGO online ATE | FGO smoothed ATE |
|---|---|---|---|
| none (VO + IMU) | 0.331 | 0.281 | 0.278 |
| every 2 s | 0.088 | 0.088 | **0.056** |
| every 5 s | 0.130 | 0.130 | 0.085 |
| every 10 s | 0.142 | 0.141 | 0.114 |
| every 5 s, 1.0 s latency | 0.141 | 0.141 | 0.096 |

Simulation with a consistent noise model:

- ESKF ANEES is 5.75 with absolute fixes and 8.0 without, against an expected 6.
- VO NIS is 6.0.
- FGO smoothing cuts the error by about 40% compared with the filter.

### Takeaways

- **Relative VO plus stochastic cloning** fixes the attitude problem. Unaligned rotation error drops from 92° for
  pure VO to 7°, and the IMU keeps roll and pitch observable.
- **The VO noise on real data is heavy tailed.** The median NIS is 0.1 but the mean is about 12, so a Gaussian
  R is wrong whichever way it is tuned. Huber weighting halves the error.
- **A late fix must not be applied as current.** At 1 s latency a naive update causes 18° of rotation error,
  against 2.6° with rollback and replay. The factor graph handles this natively.
- **The factor graph's online estimate equals the ESKF's** for the same measurements, as theory predicts. Its
  gain is the smoothed (lagged) estimate, which is 25–40% better.
- **Real-data NEES is 130–170** for every variant, so the filters are over-confident on TUM-VI. Likely causes
  are VO scale bias from SGBM depth, heavy-tailed outliers, and camera-IMU time offset or extrinsic errors.
  Online estimation of the time offset and extrinsics is the next step.

## Quick start

See [python_implementation/README.md](python_implementation/README.md) and
[cpp_implementation/README.md](cpp_implementation/README.md).

## Data

TUM-VI is distributed by TU Munich under its own terms and is not included in this repository.
