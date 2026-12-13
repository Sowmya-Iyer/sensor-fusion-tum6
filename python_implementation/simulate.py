"""Monte-Carlo consistency test of eskf.ESKF on a simulated ground-vehicle trajectory.

Truth is generated with the same discrete IMU integrator, so with correct Jacobians and noise
models the average pose NEES should be ~6 and the average VO / abs NIS ~6.

usage: python -I simulate.py eskf [runs] [seconds]    # ESKF NEES / NIS Monte Carlo
       python -I simulate.py fgo  [runs] [seconds]    # ESKF vs factor graph (online and smoothed)
"""
import os
import sys

import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eskf import ESKF, so3_exp  # noqa: E402

G = np.array([0, 0, -9.80665])
IMU_HZ, CAM_HZ, ABS_PERIOD = 200, 20, 2.0
SA, SG, SBA, SBG = 0.02, 0.002, 0.001, 1e-4          # continuous densities used by sim AND filter
VO_ST, VO_SR = 0.01, np.radians(0.5)                   # per-frame VO noise (1 sigma)
ABS_ST, ABS_SR = 0.05, np.radians(2.0)


def commands(t):
    """Indoor ground vehicle: drive, turn, stop, reverse; small floor-induced roll/pitch."""
    speed_acc = 0.6 * np.sin(0.25 * t) + 0.3 * np.sin(0.9 * t)
    yaw_rate = 0.35 * np.sin(0.15 * t) + 0.2 * np.sign(np.sin(0.05 * t)) * (np.sin(0.4 * t) > 0.6)
    wx = 0.03 * np.sin(2.1 * t)
    wy = 0.03 * np.cos(1.7 * t)
    return speed_acc, np.array([wx, wy, yaw_rate])


def simulate(seconds, rng):
    dt = 1.0 / IMU_HZ
    n = int(seconds * IMU_HZ)
    p, v, R = np.zeros(3), np.zeros(3), np.eye(3)
    ba = rng.normal(0, 0.05, 3)
    bg = rng.normal(0, 0.005, 3)
    T, IMU = [], []
    for k in range(n):
        t = k * dt
        acc_fwd, w_b = commands(t)
        a_b_lin = np.array([acc_fwd, 0, 0]) - 0.5 * (R.T @ v)    # forward accel + drag
        a_w = R @ a_b_lin
        a_w[2] = -0.5 * v[2]                                        # stay near the floor
        f = R.T @ (a_w - G)
        T.append((t, p.copy(), v.copy(), R.copy()))
        f_m = f + ba + rng.normal(0, SA / np.sqrt(dt), 3)
        w_m = w_b + bg + rng.normal(0, SG / np.sqrt(dt), 3)
        IMU.append((t, f_m, w_m))
        # truth integration: same discrete model as the filter
        p = p + v * dt + 0.5 * a_w * dt * dt
        v = v + a_w * dt
        R = R @ so3_exp(w_b * dt)
        ba = ba + rng.normal(0, SBA * np.sqrt(dt), 3)
        bg = bg + rng.normal(0, SBG * np.sqrt(dt), 3)
    return T, IMU


def run_once(seconds, rng, use_abs=True):
    T, IMU = simulate(seconds, rng)
    step = IMU_HZ // CAM_HZ
    _, p0, v0, R0 = T[0]
    f = ESKF(p0, R0, v=v0, sigma_a=SA, sigma_g=SG, sigma_ba=SBA, sigma_bg=SBG,
             P0=(1e-6, 1e-4, 1e-6, 0.05 ** 2, 0.005 ** 2))
    Rvo = np.diag([VO_ST ** 2] * 3 + [VO_SR ** 2] * 3)
    Rab = np.diag([ABS_ST ** 2] * 3 + [ABS_SR ** 2] * 3)
    f.clone(0)
    prevT = T[0]
    nees, last_abs = [], 0.0
    for k in range(len(IMU)):
        t, fm, wm = IMU[k]
        f.propagate(fm, wm, 1.0 / IMU_HZ)
        if (k + 1) % step == 0 and k + 1 < len(T):
            tt, p, v, R = T[k + 1]
            # VO: noisy relative pose from the previous camera frame
            _, pp, _, Rp = prevT
            D = np.eye(4)
            D[:3, :3] = (Rp.T @ R) @ so3_exp(rng.normal(0, VO_SR, 3))
            D[:3, 3] = Rp.T @ (p - pp) + rng.normal(0, VO_ST, 3)
            f.update_vo(D, Rvo)
            if use_abs and tt - last_abs >= ABS_PERIOD:
                A = np.eye(4)
                A[:3, :3] = R @ so3_exp(rng.normal(0, ABS_SR, 3))
                A[:3, 3] = p + rng.normal(0, ABS_ST, 3)
                f.update_abs(A, Rab)
                last_abs = tt
            f.clone(k + 1)
            prevT = T[k + 1]
            Tg = np.eye(4)
            Tg[:3, :3], Tg[:3, 3] = R, p
            nees.append(f.nees(Tg))
    return np.array(nees), f.stats


def fgo_check(runs=3, seconds=60.0):
    """ESKF vs fixed-lag smoother on the same simulated data (keyframe every 4 camera frames)."""
    from fgo import FixedLagSmoother, Node
    from metrics import evaluate
    rng = np.random.default_rng(3)
    for r in range(runs):
        T, IMU = simulate(seconds, rng)
        step = IMU_HZ // CAM_HZ
        kf_every = 4
        _, p0, v0, R0 = T[0]
        prior = (1e-6, 1e-4, 1e-6, 0.05 ** 2, 0.005 ** 2)
        sm = FixedLagSmoother(Node(0.0, p0.copy(), v0.copy(), R0.copy(), np.zeros(3), np.zeros(3), 0), prior,
                              window=10, iters=3, sa=SA, sg=SG, sba=SBA, sbg=SBG)
        ek = ESKF(p0, R0, v=v0, sigma_a=SA, sigma_g=SG, sigma_ba=SBA, sigma_bg=SBG, P0=prior)
        ek.clone(0)
        Rvo = np.diag([VO_ST ** 2] * 3 + [VO_SR ** 2] * 3)
        Rab = np.diag([ABS_ST ** 2] * 3 + [ABS_SR ** 2] * 3)
        prev = T[0]
        Dc, nvo, last_kf, cam_i, last_abs = np.eye(4), 0, 0, 0, 0.0
        tt, e_f, e_g, e_e, ms = [], [], [], [], []
        for k in range(len(IMU)):
            t, fm, wm = IMU[k]
            sm.add_imu(fm, wm, 1.0 / IMU_HZ)
            ek.propagate(fm, wm, 1.0 / IMU_HZ)
            if (k + 1) % step or k + 1 >= len(T):
                continue
            cam_i += 1
            tc, p, v, R = T[k + 1]
            _, pp, _, Rp = prev
            D = np.eye(4)
            D[:3, :3] = (Rp.T @ R) @ so3_exp(rng.normal(0, VO_SR, 3))
            D[:3, 3] = Rp.T @ (p - pp) + rng.normal(0, VO_ST, 3)
            prev = T[k + 1]
            ek.update_vo(D, Rvo)
            Dc, nvo = Dc @ D, nvo + 1
            A = None
            if tc - last_abs >= ABS_PERIOD and cam_i % kf_every == 0:
                A = np.eye(4)
                A[:3, :3] = R @ so3_exp(rng.normal(0, ABS_SR, 3))
                A[:3, 3] = p + rng.normal(0, ABS_ST, 3)
                ek.update_abs(A, Rab)
                last_abs = tc
            ek.clone(cam_i)
            if cam_i % kf_every:
                continue
            c0 = time.perf_counter()
            sm.add_node(tc, cam_i)
            sm.add_rel(last_kf, cam_i, Dc, Rvo * nvo)
            if A is not None:
                sm.add_abs(cam_i, A, Rab)
            sm.optimize()
            ms.append((time.perf_counter() - c0) * 1e3)
            Dc, nvo, last_kf = np.eye(4), 0, cam_i
            Tg = np.eye(4)
            Tg[:3, :3], Tg[:3, 3] = R, p
            tt.append(tc); e_f.append(sm.latest().T()); e_e.append(ek.pose()); e_g.append(Tg)
        sm_d = {fid: T_ for fid, _, T_ in sm.marginalised}
        for n in sm.win:
            sm_d[n.fid] = n.T()
        e_s = [sm_d[cam] for cam in range(kf_every, cam_i + 1, kf_every)][:len(e_g)]
        a_f, a_e, a_s = (evaluate(tt, e, e_g, align=False) for e in (e_f, e_e, e_s))
        print(f"sim run {r}: unaligned ATE  ESKF {a_e['ate']['rmse']:.3f} m / {a_e['rot_deg']['rmse']:.2f} deg | "
              f"FGO online {a_f['ate']['rmse']:.3f} / {a_f['rot_deg']['rmse']:.2f} | FGO smoothed {a_s['ate']['rmse']:.3f} / "
              f"{a_s['rot_deg']['rmse']:.2f} | FGO step {np.mean(ms):.0f} ms  VO chi2 mean {np.mean(sm.stats['vo_chi']):.1f}/6",
              flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "eskf"
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else (10 if mode == "eskf" else 3)
    secs = float(sys.argv[3]) if len(sys.argv) > 3 else 60.0
    if mode == "fgo":
        fgo_check(runs, secs)
        return
    rng = np.random.default_rng(1)
    for use_abs in (False, True):
        N, vn, an = [], [], []
        for _ in range(runs):
            nees, st = run_once(secs, rng, use_abs)
            N.append(nees)
            vn += st["vo_nis"]
            an += st["abs_nis"]
        N = np.array(N)
        avg_nees = N.mean(0)  # ANEES over runs, per time step
        from scipy.stats import chi2
        lo, hi = chi2.ppf([0.025, 0.975], 6 * runs) / runs
        inside = np.mean((avg_nees > lo) & (avg_nees < hi)) * 100
        print(f"abs={'on ' if use_abs else 'off'}  runs={runs} x {secs:.0f}s  "
              f"ANEES mean {avg_nees.mean():.2f} (expect 6, 95% band per step [{lo:.2f},{hi:.2f}], {inside:.0f}% of steps inside)  "
              f"VO NIS mean {np.mean(vn):.2f} (expect 6)" + (f"  abs NIS mean {np.mean(an):.2f}" if an else ""))


if __name__ == "__main__":
    main()
