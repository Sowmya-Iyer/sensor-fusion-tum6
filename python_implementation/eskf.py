"""Error-state Kalman filter (ESKF) for IMU + visual odometry + absolute pose fixes.

Nominal state : p, v (world, z-up), R (body->world), ba, bg
Error state   : dx = [dp, dv, dtheta, dba, dbg | dp_c, dtheta_c]   (15 + 6 clone = 21)
                dtheta is a LOCAL (body) attitude error:  R_true = R_hat * Exp(dtheta)

Design:
  * IMU is propagated sample by sample (zero-order hold), continuous-time noise densities.
  * VO is fused as a RELATIVE pose between the pose cloned at the VO source frame and the
    current pose (stochastic cloning). The correlation between the two poses is kept in P,
    so VO information is never double counted.
  * Absolute pose fixes are ordinary 6-DoF pose updates.
  * Optional chi-square gate (hard) and Huber weighting (soft) per update; NIS is logged.
"""
import numpy as np

from geometry import I3, skew, so3_exp, so3_log  # noqa: F401  (re-exported for convenience)


class ESKF:
    NX = 21

    def __init__(self, p, R, v=None, ba=None, bg=None, *, gravity=9.80665,
                 sigma_a=0.02, sigma_g=0.002, sigma_ba=0.001, sigma_bg=1e-4,
                 P0=(1e-4, 0.25, 1e-4, 0.04, 1e-4)):
        """sigma_* are CONTINUOUS densities: accel m/s^2/sqrt(Hz), gyro rad/s/sqrt(Hz),
        bias random walks m/s^3/sqrt(Hz), rad/s^2/sqrt(Hz).
        P0 = variances of (p, v, theta, ba, bg) at start."""
        self.p = np.array(p, float)
        self.v = np.zeros(3) if v is None else np.array(v, float)
        self.R = np.array(R, float)
        self.ba = np.zeros(3) if ba is None else np.array(ba, float)
        self.bg = np.zeros(3) if bg is None else np.array(bg, float)
        self.g = np.array([0.0, 0.0, -gravity])
        self.sa2, self.sg2, self.sba2, self.sbg2 = sigma_a ** 2, sigma_g ** 2, sigma_ba ** 2, sigma_bg ** 2
        self.P = np.zeros((self.NX, self.NX))
        for k, var in enumerate(P0):
            self.P[3 * k:3 * k + 3, 3 * k:3 * k + 3] = var * I3
        self.pc, self.Rc, self.clone_id = None, None, None
        self.clone(None)
        self.stats = dict(vo_nis=[], abs_nis=[], vo_rej=0, abs_rej=0)

    # ------------------------------------------------------------------ propagation
    def propagate(self, f, w, dt):
        """One IMU interval with zero-order-hold specific force f and rate w (body frame)."""
        if dt <= 0:
            return
        a_b = f - self.ba
        w_b = w - self.bg
        R = self.R
        a_w = R @ a_b + self.g
        self.p = self.p + self.v * dt + 0.5 * a_w * dt * dt
        self.v = self.v + a_w * dt
        dR = so3_exp(w_b * dt)
        self.R = R @ dR

        F = np.eye(15)
        F[0:3, 3:6] = I3 * dt
        F[3:6, 6:9] = -R @ skew(a_b) * dt
        F[3:6, 9:12] = -R * dt
        F[6:9, 6:9] = dR.T
        F[6:9, 12:15] = -I3 * dt
        Q = np.zeros((15, 15))
        Q[3:6, 3:6] = self.sa2 * dt * I3
        Q[6:9, 6:9] = self.sg2 * dt * I3
        Q[9:12, 9:12] = self.sba2 * dt * I3
        Q[12:15, 12:15] = self.sbg2 * dt * I3

        P = self.P
        P15 = F @ P[:15, :15] @ F.T + Q
        Pxc = F @ P[:15, 15:]
        P[:15, :15] = P15
        P[:15, 15:] = Pxc
        P[15:, :15] = Pxc.T

    # ------------------------------------------------------------------ cloning
    def clone(self, frame_id):
        """Replace the clone with the current pose (marginalises the previous clone)."""
        self.pc, self.Rc, self.clone_id = self.p.copy(), self.R.copy(), frame_id
        J = np.zeros((6, 15))
        J[0:3, 0:3] = I3
        J[3:6, 6:9] = I3
        P15 = self.P[:15, :15]
        self.P[15:, 15:] = J @ P15 @ J.T
        self.P[:15, 15:] = P15 @ J.T
        self.P[15:, :15] = J @ P15

    # ------------------------------------------------------------------ updates
    def _inject(self, dx):
        self.p = self.p + dx[0:3]
        self.v = self.v + dx[3:6]
        self.R = self.R @ so3_exp(dx[6:9])
        self.ba = self.ba + dx[9:12]
        self.bg = self.bg + dx[12:15]
        self.pc = self.pc + dx[15:18]
        self.Rc = self.Rc @ so3_exp(dx[18:21])
        # reset Jacobian ~ I (first order), as in most ESKF implementations

    def _update(self, r, H, Rm, gate, huber_k=None):
        S = H @ self.P @ H.T + Rm
        Sinv_r = np.linalg.solve(S, r)
        nis = float(r @ Sinv_r)
        self.last_innov = (r, S)
        if gate is not None and nis > gate:
            return nis, False
        if huber_k is not None:
            d = np.sqrt(nis)
            if d > huber_k:
                # Huber weight w = k/d  <=>  inflate the measurement noise by d/k (soft outlier handling:
                # a large innovation is down-weighted, never thrown away)
                Rm = Rm * (d / huber_k)
                S = H @ self.P @ H.T + Rm
        K = np.linalg.solve(S, H @ self.P).T
        self._inject(K @ r)
        A = np.eye(self.NX) - K @ H
        self.P = A @ self.P @ A.T + K @ Rm @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return nis, True

    def _vo_residual(self, D):
        u = self.Rc.T @ (self.p - self.pc)
        dR_hat = self.Rc.T @ self.R
        r = np.concatenate([D[:3, 3] - u, so3_log(dR_hat.T @ D[:3, :3])])
        H = np.zeros((6, self.NX))
        H[0:3, 0:3] = self.Rc.T
        H[0:3, 15:18] = -self.Rc.T
        H[0:3, 18:21] = skew(u)
        H[3:6, 6:9] = I3
        H[3:6, 18:21] = -dR_hat.T
        return r, H

    def vo_innovation(self, D, Rm):
        """Innovation and its covariance WITHOUT updating (shadow test of a source on probation)."""
        r, H = self._vo_residual(D)
        return r, H @ self.P @ H.T + Rm

    def update_vo(self, D, Rm, gate=None, huber_k=None):
        """D: 4x4 body-frame displacement from the cloned frame to now (T_clone^-1 * T_now)."""
        r, H = self._vo_residual(D)
        nis, ok = self._update(r, H, Rm, gate, huber_k)
        self.stats["vo_nis"].append(nis)
        if not ok:
            self.stats["vo_rej"] += 1
        return ok

    def update_abs(self, T, Rm, gate=None, huber_k=None):
        """T: 4x4 absolute world pose of the body."""
        r = np.concatenate([T[:3, 3] - self.p, so3_log(self.R.T @ T[:3, :3])])
        H = np.zeros((6, self.NX))
        H[0:3, 0:3] = I3
        H[3:6, 6:9] = I3
        nis, ok = self._update(r, H, Rm, gate, huber_k)
        self.stats["abs_nis"].append(nis)
        if not ok:
            self.stats["abs_rej"] += 1
        return ok

    def relocalise(self, T, pos_var, rot_var, vel_var=0.25):
        """Reset the pose to an absolute fix (after dead reckoning / a stop, or detected filter drift).
        Biases and velocity are kept; their correlations with the pose are dropped."""
        self.p = T[:3, 3].copy()
        self.R = T[:3, :3].copy()
        P = np.zeros_like(self.P)
        P[9:15, 9:15] = self.P[9:15, 9:15]
        P[0:3, 0:3] = pos_var * I3
        P[3:6, 3:6] = vel_var * I3
        P[6:9, 6:9] = rot_var * I3
        self.P = P
        self.clone(self.clone_id)

    def reopen_motion(self, pos_var, vel_var):
        """Re-open position / velocity uncertainty (e.g. after the filter was frozen through an IMU outage)."""
        for sl, var in ((slice(0, 3), pos_var), (slice(3, 6), vel_var)):
            d = np.maximum(np.diag(self.P[sl, sl]), var)
            self.P[sl, :] = 0.0
            self.P[:, sl] = 0.0
            self.P[sl, sl] = np.diag(d)

    def reopen_bias(self, sigma_ba, sigma_bg):
        """Re-open the bias uncertainty (supervisor suspects a bias shift) so the next updates re-estimate it."""
        for sl, var in ((slice(9, 12), sigma_ba ** 2), (slice(12, 15), sigma_bg ** 2)):
            d = np.maximum(np.diag(self.P[sl, sl]), var)
            self.P[sl, :] = 0.0
            self.P[:, sl] = 0.0
            self.P[sl, sl] = np.diag(d)

    # ------------------------------------------------------------------ outputs
    def pose(self):
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = self.p
        return T

    def pose_cov(self):
        idx = [0, 1, 2, 6, 7, 8]
        return self.P[np.ix_(idx, idx)]

    def nees(self, T_gt):
        e = np.concatenate([T_gt[:3, 3] - self.p, so3_log(self.R.T @ T_gt[:3, :3])])
        return float(e @ np.linalg.solve(self.pose_cov(), e))
