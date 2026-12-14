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

On top of the ESKF sits a **fail-operational supervisor**: input checks, sensor health, fault isolation and a
FULL → DEGRADED → DEAD_RECKONING → CONTROLLED_STOP mode ladder. It is validated by injecting faults into the
recorded run (see [Fail-operational pose](#fail-operational-pose)).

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

## Fail-operational pose

`fail_operational.py` / `fail_operational.hpp` supervise the ESKF so that the pose degrades in a known way
instead of silently going wrong.

| Mode | Entered when | Left when |
|---|---|---|
| FULL | IMU, VO and absolute fixes all healthy | – |
| DEGRADED | one aiding source failed, or a fault is suspected but not yet isolated | everything healthy for 1 s |
| DEAD_RECKONING | no aiding source left (IMU only) | an aiding source is back for 1 s |
| CONTROLLED_STOP | IMU failed, dead reckoning > 2 s, 1-sigma position bound × κ > 0.5 m, or a fault not isolated within 5 s | an absolute fix re-localises the filter, then 1 s healthy |

Downgrades are immediate, while upgrades wait out a hold time so the mode does not chatter. The monitor checks
each sensor in layers:

1. **Input gate.** Each stamp must be monotonic, not in the future and not stale. A sensor that repeats an
   identical output is frozen.
2. **Innovation gate.** Each VO and absolute-fix update passes a χ² test at 99.9% with 6 DoF, and Huber weighting
   applies inside the gate. VO fails when at least half of its last 10 updates are rejected, and the absolute
   source fails after 2 consecutive rejections.
3. **Timeouts.** The limits are 50 ms for the IMU, 0.3 s for VO and 5 s for absolute fixes.
4. **VO / IMU isolation.** The monitor tracks the mean of the whitened VO translation innovations over 2 s. A
   VO scale error and an IMU bias shift both bias this mean, so VO alone cannot say which sensor is wrong. When
   the test fires, the monitor:
   - suspects both sensors and re-opens the bias covariance;
   - inflates the position covariance by the summed innovation;
   - waits for the next absolute fix as a referee.
   
   At the referee the filter rolls back to a snapshot from before the onset and replays the window twice: once
   with VO and a re-learned bias, once without VO. The replay that better explains the fix (lower NIS) wins. A
   condemned VO is excluded for 5 s and then shadow-tested for 2 s before it is fused again.
5. **Absolute-source step.** Suppose a live fix source is rejected while its fixes move consistently with the
   filter, and the filter has been FULL for 10 s. Then the source has stepped to an offset, and it is latched
   out. Without the latch, the filter's own covariance growth would eventually let it back in. The same pattern
   after a gap in the fixes, or soon after another fault, means the filter drifted, so it re-localises.
6. **IMU checks.** The IMU fails on a bias estimate beyond spec by 3σ or a frozen sensor, and becomes suspect
   when its bias estimate jumps. While it is failed the filter is frozen rather than integrating stale samples.
   When it returns, the position and velocity covariance is re-opened, and the filter stays stopped until the
   next fix re-localises it.

The thresholds come from a fault-free run (`fail_op_replay.py calibrate`):

- **κ = 1.2.** At the 99.9th percentile, error/σ is 3.31.
- **Bias-test threshold of 9.** The fault-free maximum is 7.6.
- **Bias-jump thresholds of 0.06 rad/s and 0.45 m/s² over 2 s.** The fault-free maxima are 0.021 and 0.22.

### Fault-injection validation

Faults are injected deterministically into the recorded IMU, VO and fix streams, starting 40 s into the run.
The replay is event driven, merging 200 Hz IMU, 20 Hz VO, 0.5 Hz fixes and a 20 Hz output tick by receive
time. The **unsupervised** baseline is the same ESKF with Huber weighting but no gates and no monitor.

The columns are defined as follows:

- **Detect** is the time from fault onset to the first downgrade.
- **Back to FULL** is measured from the end of the fault, or from detection for a persistent fault.
- **Max err** is the largest position error while not stopped, from onset to 5 s after the fault ends.
- **Violations** counts 20 Hz epochs, not in CONTROLLED_STOP, whose error exceeds the protection level 3κσ.
  They are split into before / after the alert.

| Injected fault | Worst mode | Detect [s] | Back to FULL [s] | Max err [m] | Violations pre / post alert | Unsupervised max err [m] | Unsupervised violations |
|---|---|---|---|---|---|---|---|
| none (nominal run) | DEGRADED ¹ | – | – | 0.26 | 0 / 0 | 0.21 | 0 |
| VO dropout 5 s | DEGRADED | 0.25 | 1.0 | 0.19 | 0 / 0 | 0.79 | 94 |
| VO frozen output 5 s | DEGRADED | 0.00 | 1.0 | 0.19 | 0 / 0 | 0.27 | 68 |
| VO scale × 1.5, 10 s | DEGRADED | 1.25 | 7.5 | 0.67 | 6 / 0 | 0.62 | 224 |
| VO stamps 0.2 s late, 5 s | DEGRADED | 0.25 | 1.0 | 0.19 | 0 / 0 | 0.16 | 0 |
| fix dropout 20 s | DEGRADED | 3.45 | 1.7 | 0.19 | 0 / 0 | 0.19 | 0 |
| fix outliers ± 2 m, 20 s | DEGRADED | 2.45 | 1.7 | 0.19 | 0 / 0 | 0.68 | 261 |
| fix frozen 20 s | DEGRADED | 0.45 | 1.7 | 0.19 | 0 / 0 | 1.02 | 402 |
| fix stamps 3 s stale, 20 s | DEGRADED | 3.45 | 1.7 | 0.19 | 0 / 0 | 0.16 | 0 |
| fix source steps to a 1 m offset (persistent) | CONTROLLED_STOP ² | 2.45 | – | 0.49 | 0 / 0 | 1.17 | 1955 |
| VO + fix dropout 5 s | DEAD_RECKONING | 0.25 | 2.6 | 0.41 | 0 / 0 | 2.57 | 94 |
| VO + fix dropout 15 s | CONTROLLED_STOP | 0.25 | 2.7 | 0.44 | 0 / 0 | 1.61 | 29 |
| IMU dropout 0.5 s | CONTROLLED_STOP | 0.05 | 3.0 | 0.08 | 0 / 0 | 8.58 | 92 |
| IMU frozen output 2 s | CONTROLLED_STOP | 0.05 | 1.5 | 0.13 | 0 / 0 | 44.2 | 122 |
| IMU gyro bias step 0.05 rad/s (persistent) | DEGRADED | 3.75 | 6.8 | 0.46 | 3 / 81 | 2.97 (162° rot) | 1791 |
| IMU accel bias step 0.5 m/s² (persistent) | DEGRADED | 1.80 | 6.8 | 0.57 | 16 / 28 | 1.32 | 1029 |
| IMU stamps: every 10th 8 ms backwards, 10 s | FULL ³ | – | – | 0.15 | 0 / 0 | 0.17 | 0 |
| IMU clock jump + 0.5 s for 1 s | CONTROLLED_STOP | 0.05 | 2.5 | 0.08 | 0 / 0 | 10.3 | 113 |

¹ Four short DEGRADED episodes, 6% of the run, are genuine ICP failures in the recording, where most VO updates
in a 0.5 s window fail the χ² gate.
² The source is latched out at 2.45 s, and the system then runs DEGRADED on VO + IMU. It stops 76 s later,
when a genuine VO failure leaves no aiding source for more than 2 s.
³ The out-of-order samples are dropped by the input gate, so the system never leaves FULL.

All 18 scenarios reach the intended worst mode and recover as specified. The C++ port reproduces the table
exactly (`cpp_implementation/apps/fail_op_replay.cpp`).

### What the validation shows

- **The unsupervised filter cannot tell that it is wrong.** A frozen IMU leaves it 44 m off. A fix source with a
  1 m offset puts 1,955 epochs outside its own bound. With supervision, 16 of the 18 scenarios have no
  violations after the alert. The pre-alert violations (at most 16 epochs, under 1 s) are the time-to-alert
  exposure for slow faults.
- **Isolation needs a third opinion.** A VO scale error and an IMU bias shift look the same in the VO
  innovations, so the two-hypothesis replay against the next absolute fix settles it. For the gyro bias the fix
  NIS is 1.9 with VO and 530 without, so the IMU is at fault. For the VO scale error it is 109 with VO and 13.6
  without, so VO is at fault.
- **A step in an absolute source looks like filter drift** once the filter covariance has grown. The decision
  therefore rests on context (how long the filter has been trusted, and whether the fixes were absent), not on
  the χ² value alone.

### Limitations

- **The IMU bias scenarios still have 28–81 epochs over the bound after the alert.** The isolation is correct
  and the error stays at most 0.57 m, against 1.3–3.0 m unsupervised. But the re-learned bias converges more
  slowly than its covariance claims. This is the same over-confidence as the NEES of 130–170 above.
- **Supervision does not make the VO scale fault more accurate.** The error is 0.67 m against 0.62 m. What it
  changes is that the error stays inside the protection level, with 0 violations against 224.
- **The thresholds and κ come from the same recording the scenarios run on.** The validation is therefore not
  independent. Hold-out sequences (room2 to room6) are the next step.
- **Slow faults take 1.3–3.8 s to detect.** This is set by the 2 s innovation-mean window.
- **The absolute fixes are synthetic**, generated from motion capture plus noise.

## Quick start

See [python_implementation/README.md](python_implementation/README.md) and
[cpp_implementation/README.md](cpp_implementation/README.md).

## Data

TUM-VI is distributed by TU Munich under its own terms and is not included in this repository.
