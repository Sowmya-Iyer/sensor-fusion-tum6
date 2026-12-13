"""Replay ICP-VO + IMU (+ optional absolute pose fixes) through the ESKF and the fixed-lag smoother on
TUM-VI and report trajectory errors against motion-capture ground truth.

usage:
  python -I replay.py <dataset_root> <cache_dir> eskf     # VO-only baseline + ESKF variants (~3 min)
  python -I replay.py <dataset_root> <cache_dir> fgo      # ESKF vs factor graph (~30 min in Python)
  python -I replay.py <dataset_root> <cache_dir> sweep    # VO / IMU noise sweep for the ESKF

Absolute pose fixes are SYNTHETIC: ground truth + N(0, 5 cm) + N(0, 2 deg), seeded, so every method sees
the identical fix stream. They stand in for an external localiser (map matching, fiducials, UWB ...).
"""
import copy
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tumvi import TumVI                    # noqa: E402
from frontend import frontend             # noqa: E402
from vo_icp import vo_sources              # noqa: E402
from metrics import evaluate, stats, to_T  # noqa: E402
from geometry import rpy_to_R              # noqa: E402
from eskf import ESKF                      # noqa: E402
from fgo import FixedLagSmoother, Node     # noqa: E402

# TUM-VI dso/imu_config.yaml (white noise x2, random walk x10 as provided by the dataset authors)
TUMVI_IMU = dict(sigma_a=0.0028, sigma_g=0.00016, sigma_ba=0.00086, sigma_bg=0.000022)
P0 = (1e-4, 0.25, 1e-4, 0.04, 1e-4)        # initial variances of p, v, theta, ba, bg
VO_SIGMA = (0.01, np.radians(0.5))          # per-frame VO noise (from the sweep)
ABS_SIGMA = (0.05, np.radians(2.0))
KEY = "icp"


def gt_T(ds, t):
    g = ds.gt_pose_at(t)
    return None if g is None else to_T(g[0], g[1])


def static_bias(ds, R0, n=10):
    bg = ds.gyro[:n].mean(0)
    ba = ds.accel[:n].mean(0) - R0.T @ np.array([0, 0, 9.80665])
    return ba, bg


def synth_fix(rng, G):
    n = rng.normal(0, 1, 6)
    A = np.eye(4)
    A[:3, :3] = rpy_to_R(n[3:] * ABS_SIGMA[1]) @ G[:3, :3]
    A[:3, 3] = G[:3, 3] + n[:3] * ABS_SIGMA[0]
    return A


# ---------------------------------------------------------------------------------------------- VO only
def run_vo_only(ds, fe, T_imu_cam):
    times, est, gts = [], [], []
    T = None
    Ti = np.linalg.inv(T_imu_cam)
    for t, (ok, D, s, d) in zip(fe["times"], fe[KEY]):
        G = gt_T(ds, t)
        if T is None:
            if G is None:
                continue
            T = G.copy()
        if ok:
            T = T @ (T_imu_cam @ D @ Ti)
        if G is not None:
            times.append(t); est.append(T.copy()); gts.append(G)
    return times, est, gts


# ---------------------------------------------------------------------------------------------- ESKF
def run_eskf(ds, fe, T_imu_cam, *, abs_period=None, seed=0, vo_sigma=VO_SIGMA, imu_scale=1.0,
             gate_vo=None, gate_abs=None, huber_k=None, adaptive=False, abs_latency=0.0, latency_mode="rollback"):
    """latency_mode: 'rollback' = restore the filter snapshot at the fix's capture frame, apply, replay;
                     'naive'    = apply the late fix as if it measured the CURRENT pose."""
    rng = np.random.default_rng(seed)
    Ti = np.linalg.inv(T_imu_cam)
    src_of, resets = vo_sources(fe[KEY])
    imu = {k: v * imu_scale for k, v in TUMVI_IMU.items()}
    Rvo0 = np.diag([vo_sigma[0] ** 2] * 3 + [vo_sigma[1] ** 2] * 3)
    Rab = np.diag([ABS_SIGMA[0] ** 2] * 3 + [ABS_SIGMA[1] ** 2] * 3)
    times_all = fe["times"]
    st = dict(f=None, t_cur=None, k=None, scale=1.0)
    pending, snaps = [], {}
    last_abs = -1e9
    times, est, gts, nees, step_ms = [], [], [], [], []

    def propagate_to(t):
        f = st["f"]
        while st["k"] + 1 < len(ds.imu_t) and ds.imu_t[st["k"] + 1] <= t:
            k = max(st["k"], 0)
            f.propagate(ds.accel[k], ds.gyro[k], ds.imu_t[st["k"] + 1] - st["t_cur"])
            st["t_cur"] = ds.imu_t[st["k"] + 1]
            st["k"] += 1
        k = max(st["k"], 0)
        f.propagate(ds.accel[k], ds.gyro[k], t - st["t_cur"])
        st["t_cur"] = t

    def vo_step(i):
        ok, D = fe[KEY][i][0], fe[KEY][i][1]
        f = st["f"]
        if ok and src_of.get(i) == f.clone_id:
            n0 = len(f.stats["vo_nis"])
            f.update_vo(T_imu_cam @ D @ Ti, Rvo0 * st["scale"], gate_vo, huber_k)
            if adaptive and len(f.stats["vo_nis"]) > n0:
                # covariance matching: nudge the VO noise scale so that E[NIS] -> 6
                st["scale"] = float(np.clip(st["scale"] * (f.stats["vo_nis"][-1] / 6.0) ** 0.05, 0.02, 50.0))

    def clone_step(i):
        if fe[KEY][i][0] or i in resets:
            st["f"].clone(i)

    def snapshot():
        return (copy.deepcopy(st["f"]), st["t_cur"], st["k"], st["scale"])

    for i, (t, (ok, D, s, d)) in enumerate(zip(times_all, fe[KEY])):
        G = gt_T(ds, t)
        if st["f"] is None:
            if G is None:
                continue
            ba, bg = static_bias(ds, G[:3, :3])
            st["f"] = ESKF(G[:3, 3], G[:3, :3], ba=ba, bg=bg, P0=P0, **imu)
            st["f"].clone(i)
            st["t_cur"] = t
            st["k"] = int(np.searchsorted(ds.imu_t, t, side="right")) - 1
            snaps[i] = snapshot()
        else:
            c0 = time.perf_counter()
            propagate_to(t)
            vo_step(i)
            if ok and abs_period is not None and G is not None and t - last_abs >= abs_period:
                pending.append((t + abs_latency, i, synth_fix(rng, G)))
                last_abs = t
            ready = [p for p in pending if p[0] <= t + 1e-9]
            pending = [p for p in pending if p[0] > t + 1e-9]
            replay_from = None
            for (_, ic, A) in ready:
                if ic == i or latency_mode == "naive":
                    st["f"].update_abs(A, Rab, gate_abs, huber_k)
                elif snaps.get(ic) is not None:
                    fs, tc, kc, sc = snaps[ic]
                    st["f"], st["t_cur"], st["k"], st["scale"] = copy.deepcopy(fs), tc, kc, sc
                    st["f"].update_abs(A, Rab, gate_abs, huber_k)   # snapshot is pre-clone at ic
                    replay_from = ic
            if replay_from is not None:
                clone_step(replay_from)
                for j in range(replay_from + 1, i + 1):
                    propagate_to(times_all[j])
                    vo_step(j)
                    if j < i:
                        snaps[j] = snapshot()
                        clone_step(j)
            snaps[i] = snapshot() if abs_latency > 0 else None
            clone_step(i)
            for j in [j for j in snaps if times_all[j] < t - 2 * abs_latency - 1e-6]:
                del snaps[j]
            step_ms.append((time.perf_counter() - c0) * 1e3)
        if G is not None:
            times.append(t)
            est.append(st["f"].pose())
            gts.append(G)
            nees.append(st["f"].nees(G))
    run_eskf.final_scale = st["scale"]
    return times, est, gts, st["f"], np.array(nees), step_ms


# ---------------------------------------------------------------------------------------------- factor graph
def run_fgo(ds, fe, T_imu_cam, *, kf_step=4, window=10, iters=3, abs_period=None, abs_latency=0.0,
            vo_sigma=VO_SIGMA, robust=True, seed=0):
    rng = np.random.default_rng(seed)
    Ti = np.linalg.inv(T_imu_cam)
    src_of, resets = vo_sources(fe[KEY])
    imu = dict(sa=TUMVI_IMU["sigma_a"], sg=TUMVI_IMU["sigma_g"], sba=TUMVI_IMU["sigma_ba"], sbg=TUMVI_IMU["sigma_bg"])
    Rvo = np.diag([vo_sigma[0] ** 2] * 3 + [vo_sigma[1] ** 2] * 3)
    Rab = np.diag([ABS_SIGMA[0] ** 2] * 3 + [ABS_SIGMA[1] ** 2] * 3)
    sm = None
    online, pending, step_ms = [], [], []
    last_abs = -1e9
    for i, (t, (ok, D, s, d)) in enumerate(zip(fe["times"], fe[KEY])):
        G = gt_T(ds, t)
        if sm is None:
            if G is None:
                continue
            ba, bg = static_bias(ds, G[:3, :3])
            sm = FixedLagSmoother(Node(t, G[:3, 3].copy(), np.zeros(3), G[:3, :3].copy(), ba, bg, i), P0,
                                  window=window, iters=iters, robust=robust, **imu)
            t_cur = t
            k = int(np.searchsorted(ds.imu_t, t, side="right")) - 1
            last_kf, chain_end, chain_ok, Dc, nvo = i, i, True, np.eye(4), 0
            online.append((t, sm.latest().T(), G, i))
            continue
        while k + 1 < len(ds.imu_t) and ds.imu_t[k + 1] <= t:
            sm.add_imu(ds.accel[max(k, 0)], ds.gyro[max(k, 0)], ds.imu_t[k + 1] - t_cur)
            t_cur = ds.imu_t[k + 1]
            k += 1
        sm.add_imu(ds.accel[max(k, 0)], ds.gyro[max(k, 0)], t - t_cur)
        t_cur = t
        if ok:                                    # chain VO from the last keyframe to this frame
            if chain_ok and src_of.get(i) == chain_end:
                Dc = Dc @ (T_imu_cam @ D @ Ti)
                nvo += 1
            else:
                chain_ok = False
            chain_end = i
        elif i in resets:
            chain_ok, chain_end = False, i
        # keyframe every kf_step frames, plus one at every fix-capture frame (same fix stream as the ESKF)
        fix_due = ok and abs_period is not None and G is not None and t - last_abs >= abs_period
        if i - last_kf < kf_step and not fix_due:
            continue
        c0 = time.perf_counter()
        sm.add_node(t, i)
        if chain_ok and chain_end == i and nvo > 0:
            sm.add_rel(last_kf, i, Dc, Rvo * nvo)
        if fix_due:
            pending.append((t + abs_latency, i, synth_fix(rng, G)))
            last_abs = t
        ready = [p for p in pending if p[0] <= t + 1e-9]
        pending = [p for p in pending if p[0] > t + 1e-9]
        for (_, fid, A) in ready:
            sm.add_abs(fid, A, Rab)               # attaches to the capture keyframe if still in the window
        sm.optimize()
        step_ms.append((time.perf_counter() - c0) * 1e3)
        online.append((t, sm.latest().T(), G, i))
        last_kf, chain_end, chain_ok, Dc, nvo = i, i, True, np.eye(4), 0
    smoothed = {fid: (tt, T) for fid, tt, T in sm.marginalised}
    for n in sm.win:
        smoothed[n.fid] = (n.t, n.T())
    return online, smoothed, sm, step_ms


# ---------------------------------------------------------------------------------------------- reporting
def metrics_row(tt, E, G):
    a = evaluate(tt, E, G)
    u = evaluate(tt, E, G, align=False)
    return dict(ATE=a["ate"]["rmse"], rot=a["rot_deg"]["rmse"], RPE_t=a["rpe_t"]["rmse"], RPE_r=a["rpe_r_deg"]["rmse"],
                uATE=u["ate"]["rmse"], urot=u["rot_deg"]["rmse"], final=u["final_err_m"])


def show(name, m, extra=""):
    print(f"{name:50s} ATE {m['ATE']:6.3f} rot {m['rot']:5.1f}  RPE1s {m['RPE_t']:.3f}/{m['RPE_r']:4.1f} | "
          f"uATE {m['uATE']:6.3f} urot {m['urot']:5.1f} final {m['final']:5.2f} {extra}", flush=True)


def eskf_extra(f, nees):
    vn, an = np.array(f.stats["vo_nis"]), np.array(f.stats["abs_nis"])
    s = f"| VO NIS {vn.mean():5.1f} (med {np.median(vn):3.1f})"
    if len(an):
        s += f" abs NIS {an.mean():6.1f}"
    return s + f" NEES {nees.mean():6.1f} (med {np.median(nees):5.1f})"


def mode_eskf(ds, fe, out):
    T = ds.T_imu_rect
    res = {}
    tt, e, g = run_vo_only(ds, fe, T)
    res["VO only"] = metrics_row(tt, e, g)
    show("VO only (ICP)", res["VO only"])
    H = dict(huber_k=3.0)
    HA = dict(huber_k=3.0, adaptive=True)
    for name, kw in [
        ("ESKF, VO only", dict()),
        ("ESKF, abs 2s", dict(abs_period=2.0)),
        ("ESKF, abs 5s", dict(abs_period=5.0)),
        ("ESKF, abs 10s", dict(abs_period=10.0)),
        ("ESKF+Huber, VO only", dict(H)),
        ("ESKF+Huber, abs 5s", dict(H, abs_period=5.0)),
        ("ESKF+Huber+adaptive R, VO only", dict(HA)),
        ("ESKF+Huber+adaptive R, abs 2s", dict(HA, abs_period=2.0)),
        ("ESKF+Huber+adaptive R, abs 5s", dict(HA, abs_period=5.0)),
        ("ESKF+H+A, abs 5s, 0.3s latency, naive", dict(HA, abs_period=5.0, abs_latency=0.3, latency_mode="naive")),
        ("ESKF+H+A, abs 5s, 0.3s latency, rollback", dict(HA, abs_period=5.0, abs_latency=0.3)),
        ("ESKF+H+A, abs 5s, 1.0s latency, naive", dict(HA, abs_period=5.0, abs_latency=1.0, latency_mode="naive")),
        ("ESKF+H+A, abs 5s, 1.0s latency, rollback", dict(HA, abs_period=5.0, abs_latency=1.0)),
    ]:
        tt, e, g, f, nees, ms = run_eskf(ds, fe, T, **kw)
        m = metrics_row(tt, e, g)
        m.update(vo_nis=float(np.mean(f.stats["vo_nis"])), nees=float(nees.mean()), step_ms=float(np.mean(ms)))
        res[name] = m
        show(name, m, eskf_extra(f, nees))
    json.dump(res, open(os.path.join(out, "results_eskf.json"), "w"), indent=1)


def mode_fgo(ds, fe, out):
    T = ds.T_imu_rect
    res = {}
    for name, kw in [("VO only", dict()), ("abs 2s", dict(abs_period=2.0)), ("abs 5s", dict(abs_period=5.0)),
                     ("abs 10s", dict(abs_period=10.0)), ("abs 5s, 1.0s latency", dict(abs_period=5.0, abs_latency=1.0))]:
        online, smoothed, sm, ms = run_fgo(ds, fe, T, **kw)
        fids = [o[3] for o in online if o[2] is not None]
        tt = [o[0] for o in online if o[2] is not None]
        G = [o[2] for o in online if o[2] is not None]
        m_on = metrics_row(tt, [o[1] for o in online if o[2] is not None], G)
        m_sm = metrics_row(tt, [smoothed[f][1] for f in fids], G)
        te, Ee, Ge, f, nees, ems = run_eskf(ds, fe, T, huber_k=3.0, **kw)   # same fix stream, same timestamps
        pos = {round(x, 6): k for k, x in enumerate(te)}
        sel = [pos[round(x, 6)] for x in tt if round(x, 6) in pos]
        m_es = metrics_row([te[k] for k in sel], [Ee[k] for k in sel], [Ge[k] for k in sel])
        show(f"ESKF+Huber   | {name}", m_es, f"| {np.mean(ems):.1f} ms/frame")
        show(f"FGO online   | {name}", m_on, f"| {np.mean(ms):.0f} ms/keyframe, {len(online)} kf")
        show(f"FGO smoothed | {name}", m_sm, f"| VO chi2 mean {np.mean(sm.stats['vo_chi']):.1f}")
        res[name] = dict(eskf=m_es, fgo_online=m_on, fgo_smoothed=m_sm, fgo_ms=stats(ms), eskf_ms=stats(ems))
    json.dump(res, open(os.path.join(out, "results_fgo.json"), "w"), indent=1)


def mode_sweep(ds, fe):
    T = ds.T_imu_rect
    for vs in [(0.005, 0.25), (0.01, 0.5), (0.02, 1.0), (0.04, 2.0)]:
        for sc in (1.0, 10.0, 30.0):
            tt, e, g, f, nees, _ = run_eskf(ds, fe, T, vo_sigma=(vs[0], np.radians(vs[1])), imu_scale=sc)
            show(f"VO only  vo {vs[0]:.3f}m/{vs[1]:.2f}deg imu x{sc:g}", metrics_row(tt, e, g), eskf_extra(f, nees))


def main():
    ds = TumVI(sys.argv[1])
    fe = frontend(ds, os.path.join(sys.argv[2], "frontend.pkl"))
    mode = sys.argv[3] if len(sys.argv) > 3 else "eskf"
    {"eskf": lambda: mode_eskf(ds, fe, sys.argv[2]), "fgo": lambda: mode_fgo(ds, fe, sys.argv[2]),
     "sweep": lambda: mode_sweep(ds, fe)}[mode]()


if __name__ == "__main__":
    main()
