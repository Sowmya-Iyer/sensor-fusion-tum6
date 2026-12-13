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
apps/replay_tumvi.cpp              TUM-VI replay: ESKF variants (incl. latency rollback), ESKF vs FGO
apps/sim_consistency.cpp           Monte-Carlo NEES / NIS and ESKF vs FGO on simulated data
tests/test_jacobians.cpp           analytic vs numeric factor Jacobians, ESKF update checks
```

## Build

You need CMake 3.16 or newer, a C++17 compiler and Eigen 3.3 or newer.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release          # add -DEigen3_DIR=... if Eigen is not found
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
```

## Status

> **This port has not been compiled yet.** It was written alongside the verified Python code but has not been
> built, because there was no Eigen or CMake on the machine where it was written. The tests are the acceptance
> check:
> - `test_jacobians` must report errors below 1e-6.
> - `sim_consistency` should give an ESKF ANEES of about 6.
> - `replay_tumvi` should reproduce the Python tables in the top-level README to within floating-point
>   differences.
