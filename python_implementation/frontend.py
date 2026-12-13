"""Run the ICP visual odometry over a TUM-VI sequence once and cache the result.

usage: python -I frontend.py <dataset_root> <cache_dir>
Writes <cache_dir>/frontend.pkl with keys: times, icp (list of (ok, D, t_src, t_dst)), icp_stats,
t_depth, t_icp, valid_depth.  ~15 min for room1 on a laptop CPU (SGBM depth dominates).
"""
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tumvi import TumVI      # noqa: E402
from vo_icp import RgbdIcpVO  # noqa: E402


def frontend(ds, cache, max_frames=10 ** 9):
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    icp = RgbdIcpVO(ds.K_rect)
    out = dict(times=[], icp=[], t_depth=[], t_icp=[], valid_depth=[])
    n = min(len(ds.cam0), max_frames)
    for i in range(n):
        t0 = time.perf_counter()
        t, gray, depth = ds.frame(i)
        if depth is None:
            continue
        t1 = time.perf_counter()
        res = icp.step(gray, depth, t)
        t2 = time.perf_counter()
        out["times"].append(t)
        out["icp"].append(res)
        out["t_depth"].append(t1 - t0)
        out["t_icp"].append(t2 - t1)
        out["valid_depth"].append(float(np.isfinite(depth).mean()))
        if i % 200 == 0:
            print(f"frame {i}/{n}  icp_fail={icp.fails} icp_resets={icp.resets}", flush=True)
    out["icp_stats"] = dict(calls=icp.calls, fails=icp.fails, resets=icp.resets)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    pickle.dump(out, open(cache, "wb"))
    return out


if __name__ == "__main__":
    ds = TumVI(sys.argv[1])
    fe = frontend(ds, os.path.join(sys.argv[2], "frontend.pkl"))
    print("frames", len(fe["times"]), fe["icp_stats"])
