"""Export the cached ICP VO (already expressed in the IMU/body frame) for the C++ replay.

usage: python -I export_vo_csv.py <dataset_root> <cache_dir> [out_csv]
CSV columns (one row per camera frame, '#' header):
  t_ns, ok, src_index, reset, D00..D23 (12 numbers: top 3 rows of the 4x4 body-frame displacement)
src_index = cache row the displacement is relative to (-1 if none); reset = 1 if the VO re-seeded there.

Also writes fixes_<P>s.csv (P = 2, 5, 10): the seeded synthetic absolute fixes exactly as replay.py draws them
(columns: frame_index, t_ns, A00..A23), so the C++ replay sees bit-identical inputs.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tumvi import TumVI        # noqa: E402
from frontend import frontend  # noqa: E402
from vo_icp import vo_sources  # noqa: E402
from replay import gt_T, synth_fix  # noqa: E402


def main():
    ds = TumVI(sys.argv[1])
    fe = frontend(ds, os.path.join(sys.argv[2], "frontend.pkl"))
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(sys.argv[2], "vo_body.csv")
    src_of, resets = vo_sources(fe["icp"])
    T = ds.T_imu_rect
    Ti = np.linalg.inv(T)
    cam_ns = np.array([c[0] for c in ds.cam0], dtype=np.int64)

    def exact_ns(t):
        j = int(np.argmin(np.abs(cam_ns - int(round(t * 1e9)))))
        return int(cam_ns[j])

    with open(out, "w") as f:
        f.write("# t_ns,ok,src_index,reset," + ",".join(f"D{r}{c}" for r in range(3) for c in range(4)) + "\n")
        for i, (t, (ok, D, s, d)) in enumerate(zip(fe["times"], fe["icp"])):
            Db = T @ D @ Ti if ok else np.eye(4)
            vals = ",".join(f"{x:.12g}" for x in Db[:3, :].ravel())
            f.write(f"{exact_ns(t)},{int(bool(ok))},{src_of.get(i, -1)},{int(i in resets)},{vals}\n")
    print("wrote", out, len(fe["times"]), "rows")
    for period in (2.0, 5.0, 10.0):
        rng = np.random.default_rng(0)
        last, started = -1e9, False
        path = os.path.join(os.path.dirname(out), f"fixes_{int(period)}s.csv")
        n = 0
        with open(path, "w") as f:
            f.write("# frame_index,t_ns," + ",".join(f"A{r}{c}" for r in range(3) for c in range(4)) + "\n")
            for i, (t, (ok, D, s_, d_)) in enumerate(zip(fe["times"], fe["icp"])):
                G = gt_T(ds, t)
                if not started:              # replay starts at the first frame with ground truth
                    started = G is not None
                    continue
                if ok and G is not None and t - last >= period:
                    A = synth_fix(rng, G)
                    last = t
                    f.write(f"{i},{exact_ns(t)}," + ",".join(f"{x:.12g}" for x in A[:3, :].ravel()) + "\n")
                    n += 1
        print("wrote", path, n, "fixes")


if __name__ == "__main__":
    main()
