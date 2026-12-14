"""Fault-injection validation of the fail-operational pose on the recorded TUM-VI run.

usage:
  python -I fail_op_replay.py <dataset_root> <cache_dir> calibrate   # fault-free run -> kappa, bias thresholds
  python -I fail_op_replay.py <dataset_root> <cache_dir> scenarios   # every scenario, supervised vs unsupervised
  python -I fail_op_replay.py <dataset_root> <cache_dir> export      # nominal streams as CSV for the C++ replay

The replay is event driven: IMU samples (200 Hz), VO displacements (20 Hz), absolute fixes (0.5 Hz) and a
20 Hz output tick are merged by RECEIVE time. Every message also carries its own header stamp, which is what
the timestamp faults corrupt. Absolute fixes are the same seeded synthetic stream as replay.py (ground truth +
5 cm / 2 deg noise).

"unsupervised" = the same ESKF with Huber weighting but no input gate, no chi-square gate and no monitor: it
fuses whatever arrives. It is the baseline the supervised run is compared against.
"""
import copy
import json
import os
import sys
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tumvi import TumVI                                                   # noqa: E402
from frontend import frontend                                            # noqa: E402
from vo_icp import vo_sources                                            # noqa: E402
from replay import gt_T, synth_fix, static_bias, TUMVI_IMU, P0, VO_SIGMA, ABS_SIGMA  # noqa: E402
from eskf import ESKF                                                    # noqa: E402
from geometry import so3_log                                             # noqa: E402
from fail_operational import (FailOpConfig, HealthMonitor, Channel, MODE_NAMES, FULL, CONTROLLED_STOP,  # noqa: E402
                              FAILED)
from faults import SCENARIOS, inject                                     # noqa: E402

ABS_PERIOD = 2.0
P_IMU, P_VO, P_ABS, P_TICK = 0, 1, 2, 3
SNAP_KEEP_S = 8.0


# ------------------------------------------------------------------------------------------------ streams
def nominal_streams(ds, fe):
    """Recorded run -> receive-time-stamped message streams (nominal: stamp == receive time)."""
    T = ds.T_imu_rect
    Ti = np.linalg.inv(T)
    src_of, _ = vo_sources(fe["icp"])
    times = fe["times"]
    start = next(i for i, t in enumerate(times) if gt_T(ds, t) is not None)
    t_start = times[start]
    k0 = int(np.searchsorted(ds.imu_t, t_start, side="right"))
    imu = dict(t_rx=ds.imu_t[k0:].copy(), stamp=ds.imu_t[k0:].copy(), acc=ds.accel[k0:].copy(),
               gyr=ds.gyro[k0:].copy())
    vo, abs_ = [], []
    rng = np.random.default_rng(0)                # identical fix stream to replay.py / fixes_2s.csv
    last = -1e9
    for i in range(start + 1, len(times)):
        ok, D = fe["icp"][i][0], fe["icp"][i][1]
        t = times[i]
        if ok:
            src = src_of.get(i)
            vo.append(dict(t_rx=t, stamp=t, src_stamp=None if src is None else times[src], D=T @ D @ Ti))
        G = gt_T(ds, t)
        if ok and G is not None and t - last >= ABS_PERIOD:
            abs_.append(dict(t_rx=t, stamp=t, A=synth_fix(rng, G)))
            last = t
    G0 = gt_T(ds, t_start)
    ba, bg = static_bias(ds, G0[:3, :3])
    init = dict(t=t_start, G=G0, acc=ds.accel[k0 - 1], gyr=ds.gyro[k0 - 1], ba=ba, bg=bg)
    ticks = [times[i] for i in range(start + 1, len(times))]
    gt = {t: gt_T(ds, t) for t in ticks}
    return init, imu, vo, abs_, ticks, gt


def events(imu, vo, abs_, ticks):
    ev = [(t, P_IMU, k) for k, t in enumerate(imu["t_rx"])]
    ev += [(m["t_rx"], P_VO, k) for k, m in enumerate(vo)]
    ev += [(m["t_rx"], P_ABS, k) for k, m in enumerate(abs_)]
    ev += [(t, P_TICK, k) for k, t in enumerate(ticks)]
    ev.sort(key=lambda e: (e[0], e[1]))
    return ev


# ------------------------------------------------------------------------------------------------ replay
def run(init, imu, vo, abs_, ticks, gt, *, supervised=True, cfg=None, use_abs=True):
    cfg = cfg or FailOpConfig()
    Rvo = np.diag([VO_SIGMA[0] ** 2] * 3 + [VO_SIGMA[1] ** 2] * 3)
    Rab = np.diag([ABS_SIGMA[0] ** 2] * 3 + [ABS_SIGMA[1] ** 2] * 3)
    G0 = init["G"]
    st = dict(f=ESKF(G0[:3, 3], G0[:3, :3], ba=init["ba"], bg=init["bg"], P0=P0, **TUMVI_IMU),
              t_f=init["t"], acc=init["acc"], gyr=init["gyr"], clone=init["t"])
    st["f"].clone(0)
    mon = HealthMonitor(cfg, init["t"], use_abs=use_abs)
    ev = events(imu, vo, abs_ if use_abs else [], ticks)
    imu_used = np.zeros(len(imu["t_rx"]), bool)      # passed the input gate (what a replay may re-use)
    vo_used = np.zeros(len(vo), bool)
    abs_used = np.zeros(len(abs_), bool)
    snaps = deque()                                  # (t, event index, filter state)
    out, rollbacks = [], []

    def propagate_to(t):
        if t > st["t_f"]:
            st["f"].propagate(st["acc"], st["gyr"], t - st["t_f"])
            st["t_f"] = t

    def clone_at(stamp):
        st["f"].clone(stamp)
        st["clone"] = stamp

    def replay_hypothesis(i_now, t_back, with_vo, fix):
        """Restore the newest snapshot at or before t_back, replay events up to i_now (exclusive) under one
        hypothesis, apply the referee fix. Returns (fix NIS, accepted, resulting state)."""
        keep = [s_ for s_ in snaps if s_[0] <= t_back] or [snaps[0]]
        t_s, i_s, saved = keep[-1]
        st.update(copy.deepcopy(saved))
        if with_vo:
            st["f"].reopen_bias(cfg.reopen_sigma_ba, cfg.reopen_sigma_bg)
        st["replay_vo"] = with_vo
        for j in range(i_s + 1, i_now):
            handle(j, replay=True)
        propagate_to(fix["stamp"])
        ok = st["f"].update_abs(fix["A"], Rab, cfg.gate_abs, cfg.huber_k)
        return st["f"].stats["abs_nis"][-1], ok, {k_: st[k_] for k_ in ("f", "t_f", "acc", "gyr", "clone")}, t_s

    def handle(i, replay=False):
        t_rx, kind, k = ev[i]
        f = st["f"]
        if kind == P_IMU:
            s = imu["stamp"][k]
            if supervised and not replay:
                sample = np.concatenate([imu["acc"][k], imu["gyr"][k]])
                if mon.imu.input_gate(s, t_rx, cfg.imu_max_age, cfg.future_tol, sample, cfg.imu_frozen_n):
                    return
                imu_used[k] = True
                was_ok = mon.imu_ok(t_rx)
                mon.imu.accept_without_update(t_rx)
                if not was_ok:
                    propagate_to(s)
                    f.reopen_motion(1.0, 1.0)
                    mon.log(t_rx, "IMU back: position / velocity uncertainty re-opened")
            elif replay and not imu_used[k]:
                return
            propagate_to(s)               # unsupervised: a stamp in the future propagates ahead of time
            st["acc"], st["gyr"] = imu["acc"][k], imu["gyr"][k]

        elif kind == P_VO:
            m = vo[k]
            if not supervised:
                propagate_to(t_rx)
                f.update_vo(m["D"], Rvo, None, cfg.huber_k)   # trusts the message: relative to the last clone
                clone_at(m["stamp"])
                return
            if replay:
                if st.get("replay_vo") and vo_used[k]:
                    propagate_to(m["stamp"])
                    if m["src_stamp"] is not None and abs(m["src_stamp"] - st["clone"]) < 1e-9:
                        f.update_vo(m["D"], Rvo, cfg.gate_vo, cfg.huber_k)
                    clone_at(m["stamp"])
                return
            if mon.vo.input_gate(m["stamp"], t_rx, cfg.vo_max_age, cfg.future_tol, m["D"], cfg.vo_frozen_n):
                return
            use = mon.vo_usable(t_rx)
            if not mon.imu_ok(t_rx) or not use:
                clone_at(m["stamp"])
                return
            propagate_to(m["stamp"])
            if use == "shadow":
                if m["src_stamp"] is not None and abs(m["src_stamp"] - st["clone"]) < 1e-9:
                    mon.vo.shadow(f.vo_innovation(m["D"], Rvo))
                    mon.after_vo_shadow(t_rx)
                clone_at(m["stamp"])
                return
            vo_used[k] = True
            if m["src_stamp"] is not None and abs(m["src_stamp"] - st["clone"]) < 1e-9:
                ok = f.update_vo(m["D"], Rvo, cfg.gate_vo, cfg.huber_k)
                mon.vo.record(t_rx, ok, f.stats["vo_nis"][-1], f.last_innov)
                if mon.after_vo_update(t_rx, f) == "conflict":
                    d = mon.contamination()
                    f.reopen_bias(cfg.reopen_sigma_ba, cfg.reopen_sigma_bg)
                    f.reopen_motion((d / 3) ** 2, (d / 3 / 2.0) ** 2)   # summed innovation taken as a 3-sigma bound
                    mon.bias_hist.clear()
            clone_at(m["stamp"])
            mon.check_bias_jump(t_rx, f)

        elif kind == P_ABS:
            m = abs_[k]
            if not supervised:
                propagate_to(t_rx)
                f.update_abs(m["A"], Rab, None, cfg.huber_k)
                return
            if replay:
                if abs_used[k]:
                    propagate_to(m["stamp"])
                    f.update_abs(m["A"], Rab, cfg.gate_abs, cfg.huber_k)
                return
            if mon.abs.input_gate(m["stamp"], t_rx, cfg.abs_max_age, cfg.future_tol, m["A"], cfg.abs_frozen_n):
                return
            if mon.abs_latched or not mon.imu_ok(t_rx):
                return
            abs_used[k] = True
            propagate_to(m["stamp"])
            if mon.need_reloc and mon.state["imu"] != FAILED:
                f.relocalise(m["A"], ABS_SIGMA[0] ** 2, ABS_SIGMA[1] ** 2)
                mon.abs.record(t_rx, True)
                mon.relocalised(t_rx)
                return
            ok = f.update_abs(m["A"], Rab, cfg.gate_abs, cfg.huber_k)
            mon.abs.record(t_rx, ok, f.stats["abs_nis"][-1], f.last_innov)
            live = copy.deepcopy({k_: st[k_] for k_ in ("f", "t_f", "acc", "gyr", "clone")}) if mon.referee_due(t_rx) else None
            if mon.referee_due(t_rx) and snaps:
                onset = mon.conflict_since
                abs_used[k] = False       # the fix is applied by each hypothesis replay itself
                n_imu, ok_imu, s_imu, t_s = replay_hypothesis(i, onset - cfg.rollback_s, True, m)
                n_vo, ok_vo, s_vo, _ = replay_hypothesis(i, onset - cfg.rollback_s, False, m)
                abs_used[k] = True
                verdict = mon.referee(t_rx, n_imu, n_vo)
                if verdict is None:       # inconclusive: keep the filter as it was before the referee
                    st.update(live)
                else:
                    st.update(s_imu if verdict == "imu_bias" else s_vo)
                    ok = ok_imu if verdict == "imu_bias" else ok_vo
                    while snaps and snaps[-1][0] > t_s:
                        snaps.pop()
                    rollbacks.append((t_rx, t_s, verdict))
                    mon.bias_hist.clear()
                    mon.abs.results[-1] = (t_rx, ok, None)
                    if ok:
                        mon.abs.consec_reject, mon.abs.last_good_t = 0, t_rx
                f = st["f"]
            elif not ok:
                act = mon.abs_rejected(t_rx, m["A"], f)
                if act == "relocalise":
                    f.relocalise(m["A"], ABS_SIGMA[0] ** 2, ABS_SIGMA[1] ** 2)
                    mon.abs.record(t_rx, True)
                    mon.relocalised(t_rx)
            mon.check_bias_jump(t_rx, f)

        else:                                        # output tick
            if supervised and not replay and not mon.imu_ok(t_rx):
                st["t_f"] = max(st["t_f"], t_rx)     # IMU failed: freeze, never integrate stale samples
            else:
                propagate_to(t_rx)
            if replay:
                return
            f = st["f"]
            mode = mon.update_mode(t_rx, f) if supervised else FULL
            if supervised:
                snaps.append((t_rx, i, copy.deepcopy({k_: st[k_] for k_ in ("f", "t_f", "acc", "gyr", "clone")})))
                while snaps and snaps[0][0] < t_rx - SNAP_KEEP_S:
                    snaps.popleft()
            G = gt.get(t_rx)
            sig = float(np.sqrt(max(np.linalg.eigvalsh(f.P[0:3, 0:3]).max(), 0.0)))
            if G is not None and np.all(np.isfinite(f.p)):
                ep = float(np.linalg.norm(f.p - G[:3, 3]))
                er = float(np.degrees(np.linalg.norm(so3_log(f.R.T @ G[:3, :3]))))
            else:
                ep = er = float("nan")
            out.append((t_rx, mode, ep, er, sig, mon.last_bias))

    for i in range(len(ev)):
        handle(i)
    return np.array(out), mon, st["f"], rollbacks


# ------------------------------------------------------------------------------------------------ scoring
def score(out, t_start, faults, cfg):
    t, mode, ep, er, sig = out[:, 0], out[:, 1].astype(int), out[:, 2], out[:, 3], out[:, 4]
    rel = t - t_start
    a = min((f.t0 for f in faults), default=0.0)
    b = max((f.t1 for f in faults), default=np.inf)
    win = (rel >= a) & (rel < b + 5.0)              # fault window plus 5 s of aftermath
    worst = int(mode[win].max())
    hit = np.flatnonzero(win & (mode > FULL))
    t_det = float(rel[hit[0]] - a) if (faults and len(hit)) else None
    rec = None
    if faults:
        ref = b if np.isfinite(b) else (a + t_det if t_det is not None else np.inf)
        back = np.flatnonzero((rel >= ref) & (mode == FULL))
        rec = float(rel[back[0]] - ref) if len(back) else None
    live = (mode < CONTROLLED_STOP) & np.isfinite(ep)
    pl = 3.0 * cfg.kappa * sig
    viol = live & (ep > pl)
    t_alert = a + (t_det if t_det is not None else np.inf)
    pre = viol & win & (rel < t_alert)
    return dict(worst=MODE_NAMES[worst], t_detect=t_det, t_recover=rec,
                max_err_live=float(np.nanmax(np.where(live & win, ep, np.nan))) if (live & win).any() else float("nan"),
                max_err_fault=float(np.nanmax(ep[win])), max_rot_fault=float(np.nanmax(er[win])),
                pl_violations=int(viol.sum()), pl_violations_window=int((viol & win).sum()),
                pl_violations_before_alert=int(pre.sum()), pl_violations_after_alert=int((viol & win & ~pre).sum()),
                max_err_over_pl=float(np.nanmax(np.where(live, ep / pl, np.nan))),
                non_full_outside_window_pct=float(np.mean(mode[~win] > FULL) * 100) if (~win).any() else 0.0,
                epochs=int(len(mode)))


def timeline(out, t_start, t_from=-np.inf):
    mode = out[:, 1].astype(int)
    rel = out[:, 0] - t_start
    s, prev = [], None
    for r, m in zip(rel, mode):
        if m != prev and r >= t_from:
            s.append(f"{r:.1f} {MODE_NAMES[m][:4]}")
        prev = m
    return " > ".join(s)


# ------------------------------------------------------------------------------------------------ modes
def calibrate(ds, fe, cache):
    """Fault-free run with every threshold opened: measures what 'normal' looks like on this recording."""
    init, imu, vo, abs_, ticks, gt = nominal_streams(ds, fe)
    cfg = FailOpConfig(gyro_bias_jump=1e9, accel_bias_jump=1e9, sigma_pos_stop=1e9, kappa=1.0, vo_trans_bias=1e9)
    hist, zlog = [], []
    orig_jump, orig_rec = HealthMonitor.check_bias_jump, Channel.record

    def spy_jump(self, t, f_):
        hist.append((t, f_.bg.copy(), f_.ba.copy()))
        return orig_jump(self, t, f_)

    def spy_rec(self, t, accepted, nis=None, innov=None):
        if self.name == "vo" and accepted and innov is not None:
            zlog.append(np.linalg.solve(np.linalg.cholesky(innov[1]), innov[0]))
        return orig_rec(self, t, accepted, nis, innov)

    HealthMonitor.check_bias_jump, Channel.record = spy_jump, spy_rec
    try:
        out, mon, f, _ = run(init, imu, vo, abs_, ticks, gt, supervised=True, cfg=cfg)
    finally:
        HealthMonitor.check_bias_jump, Channel.record = orig_jump, orig_rec
    ep, sig = out[:, 2], out[:, 4]
    ok = np.isfinite(ep)
    ratio = ep[ok] / sig[ok]
    tt = np.array([h[0] for h in hist])
    BG, BA = np.array([h[1] for h in hist]), np.array([h[2] for h in hist])
    dg, da = [], []
    for i in range(len(tt)):
        j = np.searchsorted(tt, tt[i] - 2.0)
        if tt[i] - tt[j] > 1.0 and tt[i] - init["t"] > FailOpConfig.warmup_s:
            dg.append(np.abs(BG[i] - BG[j]).max())
            da.append(np.abs(BA[i] - BA[j]).max())
    Z = np.array(zlog)
    n = FailOpConfig.bias_test_n
    roll = np.array([np.abs(np.sqrt(n) * Z[i - n:i, :3].mean(0)).max() for i in range(n, len(Z) + 1)])
    res = dict(err_over_sigma_p50=float(np.median(ratio)), err_over_sigma_p999=float(np.percentile(ratio, 99.9)),
               kappa=float(np.percentile(ratio, 99.9) / 3.0),
               gyro_bias_move_max=float(np.max(dg)), accel_bias_move_max=float(np.max(da)),
               vo_trans_innov_mean_max=float(roll.max()), vo_trans_innov_mean_p99=float(np.percentile(roll, 99)),
               vo_counts=mon.vo.counts, abs_counts=mon.abs.counts, imu_counts=mon.imu.counts,
               max_err=float(np.nanmax(ep)), timeline=timeline(out, init["t"]),
               log=[(round(t - init["t"], 2), r) for t, r in mon.reasons])
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(cache, "failop_calibration.json"), "w"), indent=1)


def scenarios(ds, fe, cache):
    init, imu0, vo0, abs0, ticks, gt = nominal_streams(ds, fe)
    cfg = FailOpConfig()
    res = {}
    print(f"{'scenario':44s} {'worst mode':16s} {'ok':3s} {'detect':>7s} {'recover':>8s} {'max err':>8s} "
          f"{'PL viol pre/post alert':>22s} | {'unsupervised: max err, PL viol':>30s}", flush=True)
    for name, faults, expect, expect_rec in SCENARIOS:
        imu, vo, abs_ = inject(imu0, vo0, abs0, faults, init["t"])
        out, mon, f, rb = run(init, imu, vo, abs_, ticks, gt, supervised=True, cfg=cfg)
        sc = score(out, init["t"], faults, cfg)
        out_n, _, _, _ = run(init, imu, vo, abs_, ticks, gt, supervised=False, cfg=cfg)
        sn = score(out_n, init["t"], faults, cfg)
        a = min((fl.t0 for fl in faults), default=0.0)
        passed = sc["worst"] in expect and (not expect_rec or sc["t_recover"] is not None)
        sc.update(expected=list(expect), expected_recover=expect_rec, passed=passed, rollbacks=len(rb),
                  unsupervised=dict(max_err_fault=sn["max_err_fault"], max_rot_fault=sn["max_rot_fault"],
                                    pl_violations_window=sn["pl_violations_window"]),
                  timeline=timeline(out, init["t"], a - 0.01 if faults else -np.inf),
                  log=[(round(t - init["t"], 2), r) for t, r in mon.reasons if t - init["t"] >= a - 0.01][:30],
                  faults=[fl.label() for fl in faults])
        res[name] = sc
        det = "-" if sc["t_detect"] is None else f"{sc['t_detect']:.2f}s"
        rec = "-" if sc["t_recover"] is None else f"{sc['t_recover']:.1f}s"
        print(f"{name:44s} {sc['worst']:16s} {'yes' if passed else 'NO':3s} {det:>7s} {rec:>8s} {sc['max_err_live']:7.2f}m"
              f" {sc['pl_violations_before_alert']:10d} /{sc['pl_violations_after_alert']:4d}      |"
              f" {sn['max_err_fault']:7.2f}m {sn['max_rot_fault']:6.1f}deg {sn['pl_violations_window']:6d}", flush=True)
        if os.environ.get("FAILOP_LOG"):
            print("     ", sc["timeline"])
            for t_, r_ in sc["log"][:14]:
                print(f"        {t_:7.2f} {r_}")
    json.dump(res, open(os.path.join(cache, "results_failop.json"), "w"), indent=1)


def export(ds, fe, cache):
    """Nominal streams for the C++ replay (it injects the same deterministic faults itself)."""
    init, imu, vo, abs_, ticks, gt = nominal_streams(ds, fe)
    path = os.path.join(cache, "failop_streams")
    os.makedirs(path, exist_ok=True)
    np.savetxt(os.path.join(path, "imu.csv"), np.column_stack([imu["t_rx"], imu["stamp"], imu["acc"], imu["gyr"]]),
               fmt="%.17g", delimiter=",", header="t_rx,stamp,ax,ay,az,gx,gy,gz")
    with open(os.path.join(path, "vo.csv"), "w") as fh:
        fh.write("# t_rx,stamp,src_stamp,D00..D23\n")
        for m in vo:
            src = "nan" if m["src_stamp"] is None else f"{m['src_stamp']:.17g}"
            fh.write(f"{m['t_rx']:.17g},{m['stamp']:.17g},{src}," + ",".join(f"{x:.17g}" for x in m["D"][:3].ravel()) + "\n")
    with open(os.path.join(path, "abs.csv"), "w") as fh:
        fh.write("# t_rx,stamp,A00..A23\n")
        for m in abs_:
            fh.write(f"{m['t_rx']:.17g},{m['stamp']:.17g}," + ",".join(f"{x:.17g}" for x in m["A"][:3].ravel()) + "\n")
    with open(os.path.join(path, "init.csv"), "w") as fh:
        fh.write("# t,acc_prev(3),gyr_prev(3),G00..G23,ba(3),bg(3)\n")
        fh.write(",".join(f"{x:.17g}" for x in [init["t"], *init["acc"], *init["gyr"], *init["G"][:3].ravel(),
                                                 *init["ba"], *init["bg"]]) + "\n")
    with open(os.path.join(path, "ticks.csv"), "w") as fh:
        fh.write("# t,has_gt,G00..G23\n")
        for t in ticks:
            G = gt[t]
            fh.write(f"{t:.17g},{int(G is not None)}," + ",".join(f"{x:.17g}" for x in (G[:3].ravel() if G is not None
                                                                                       else np.zeros(12))) + "\n")
    print("wrote", path, len(imu["t_rx"]), "imu,", len(vo), "vo,", len(abs_), "fixes,", len(ticks), "ticks")


def main():
    ds = TumVI(sys.argv[1])
    fe = frontend(ds, os.path.join(sys.argv[2], "frontend.pkl"))
    {"calibrate": calibrate, "scenarios": scenarios, "export": export}[sys.argv[3]](ds, fe, sys.argv[2])


if __name__ == "__main__":
    main()
