# C++ implementation

This is a C++17 / Eigen port of the two back ends in `python_implementation`. The algorithms, state ordering,
Jacobians and noise models are the same. The VO front end stays in Python: the replay app reads the VO and the
seeded absolute fixes from CSVs written by `export_vo_csv.py`, so both languages see bit-identical inputs.

```
include/sf/geometry.hpp            SO(3) exp/log, right Jacobians
include/sf/eskf.hpp                Eskf: propagate, clone, updateVo, updateAbs (gate / Huber), NEES
include/sf/fixed_lag_smoother.hpp  Preintegration, factors, FixedLagSmoother (GN + marginalisation)
include/sf/tumvi.hpp               TUM-VI IMU / mocap readers, VO + fix CSV readers
include/sf/metrics.hpp             ATE (Umeyama), RPE, rotation error
include/sf/fail_operational.hpp    HealthMonitor: input gate, channel health, VO/IMU isolation, mode ladder
include/sf/faults.hpp              deterministic fault injection + the 18 validation scenarios
apps/replay_tumvi.cpp              TUM-VI replay: ESKF variants (incl. latency rollback), ESKF vs FGO
apps/fail_op_replay.cpp            fault-injection validation of the fail-operational pose
apps/sim_consistency.cpp           Monte-Carlo NEES / NIS and ESKF vs FGO on simulated data
tests/test_jacobians.cpp           analytic vs numeric factor Jacobians, ESKF update checks
tests/test_fail_operational.cpp    input gate, mode-ladder hysteresis, fault injection (no dataset needed)
```

## Build

You need CMake 3.16 or newer, a C++17 compiler and Eigen 3.3 or newer.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   # if Eigen is not found: -DEIGEN3_INCLUDE_DIR=/path/to/eigen-3.4.0
cmake --build build --config Release -j
ctest --test-dir build -C Release --output-on-failure
```

## Run

```bash
# once, from python_implementation/: writes vo_body.csv and fixes_{2,5,10}s.csv into $OUT
python export_vo_csv.py $DS $OUT

./build/sim_consistency 10 60
./build/replay_tumvi $DS $OUT eskf
./build/replay_tumvi $DS $OUT fgo

# fail-operational validation: export the nominal streams once, faults are injected in C++
python fail_op_replay.py $DS $OUT export            # writes $OUT/failop_streams/
./build/fail_op_replay $OUT/failop_streams results_failop_cpp.csv [--log]
```

## Verification

These results are from a build with GCC 16.2 (MinGW-w64), Eigen 3.4.0 and CMake 3.31, in Release mode.

- **`test_jacobians`:** every analytic factor Jacobian matches a numeric one to within 9e-10, and the ESKF update
  checks pass.
- **`sim_consistency 10 60`:** the ESKF ANEES is 6.27 without fixes and 6.43 with fixes every 2 s, against an
  expected 6. VO NIS is 6.0, abs NIS 5.8 and the FGO VO chi2 is 6.0. FGO smoothing gives about 0.055 m, against
  0.095 m for the ESKF.
- **`replay_tumvi eskf` and `replay_tumvi fgo`:** every row matches the Python tables in the top-level README to
  the printed precision. Both languages read the same exported VO and fix stream.
- **`fail_op_replay`:** all 18 fault scenarios match `fail_op_replay.py scenarios`. The worst mode, rollback count
  and integrity-violation counts are identical, detection and recovery times agree to 1 ms, and maximum errors
  agree to 1e-6 m. `test_fail_operational` passes.

Timing on room1_512_16 (laptop CPU, single thread):

| | Python (NumPy) | C++ (Eigen, -O3) |
|---|---|---|
| ESKF, per camera frame | 3–4 ms | 0.04–0.1 ms |
| Fixed-lag smoother, per keyframe (window 10, 3 GN iterations) | 230–1600 ms | 3–12 ms |
| Full ESKF table (13 runs over 141 s of data) | ~3 min | 3 s |
| Fail-operational suite (18 scenarios, supervised + unsupervised) | ~3.5 min | 3.2 s (about 2 µs per event) |

Set `SF_DEBUG=1` to make `sim_consistency` print statistics for each run.
