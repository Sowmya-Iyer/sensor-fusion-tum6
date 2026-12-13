"""Trajectory error metrics (TUM / evo conventions): ATE, RPE, rotation error, drift, yaw."""
import numpy as np
from geometry import qrot


def umeyama_se3(src, dst):
    """R, t minimising || dst - (R src + t) ||  (no scale)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    C = (dst - mu_d).T @ (src - mu_s) / len(src)
    U, _, Vt = np.linalg.svd(C)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    return R, mu_d - R @ mu_s


def stats(x):
    x = np.asarray(x)
    return dict(rmse=float(np.sqrt(np.mean(x ** 2))), mean=float(x.mean()), median=float(np.median(x)),
                std=float(x.std()), max=float(x.max()))


def rot_angle_deg(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(c))


def to_T(p, q):
    T = np.eye(4)
    T[:3, :3] = qrot(q)
    T[:3, 3] = p
    return T


def evaluate(times, est_T, gt_T, rpe_delta_s=1.0, align=True):
    """est_T, gt_T: lists of 4x4 world poses at the same timestamps."""
    P_e = np.array([T[:3, 3] for T in est_T])
    P_g = np.array([T[:3, 3] for T in gt_T])
    if align:
        Ra, ta = umeyama_se3(P_e, P_g)
    else:
        Ra, ta = np.eye(3), np.zeros(3)
    A = np.eye(4); A[:3, :3] = Ra; A[:3, 3] = ta
    est_a = [A @ T for T in est_T]
    P_a = np.array([T[:3, 3] for T in est_a])
    ate = np.linalg.norm(P_a - P_g, axis=1)
    rot_err = [rot_angle_deg(G[:3, :3].T @ E[:3, :3]) for E, G in zip(est_a, gt_T)]
    # yaw error (heading)
    def yaw(T):
        return np.arctan2(T[1, 0], T[0, 0])
    yaw_err = [np.degrees(abs((yaw(E) - yaw(G) + np.pi) % (2 * np.pi) - np.pi)) for E, G in zip(est_a, gt_T)]
    ate_xy = np.linalg.norm(P_a[:, :2] - P_g[:, :2], axis=1)
    # RPE over a fixed time delta
    times = np.asarray(times)
    rpe_t, rpe_r = [], []
    for i in range(len(times)):
        j = np.searchsorted(times, times[i] + rpe_delta_s)
        if j >= len(times):
            break
        dE = np.linalg.inv(est_T[i]) @ est_T[j]
        dG = np.linalg.inv(gt_T[i]) @ gt_T[j]
        err = np.linalg.inv(dG) @ dE
        rpe_t.append(np.linalg.norm(err[:3, 3]))
        rpe_r.append(rot_angle_deg(err[:3, :3]))
    path_len = float(np.sum(np.linalg.norm(np.diff(P_g, axis=0), axis=1)))
    final_err = float(np.linalg.norm(est_T[-1][:3, 3] - gt_T[-1][:3, 3]))  # unaligned endpoint
    return dict(ate=stats(ate), ate_xy=stats(ate_xy), rot_deg=stats(rot_err), yaw_deg=stats(yaw_err),
                rpe_t=stats(rpe_t) if rpe_t else None, rpe_r_deg=stats(rpe_r) if rpe_r else None,
                path_len_m=path_len, final_err_m=final_err,
                drift_pct=100.0 * final_err / path_len if path_len > 0 else float("nan"),
                n=len(times))
