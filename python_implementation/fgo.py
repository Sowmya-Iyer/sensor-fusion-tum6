"""Fixed-lag factor-graph smoother (sliding-window Gauss-Newton) for IMU + VO + absolute fixes.

Node state  : p, v (world, z-up), R (body->world), ba, bg   -- error ordering [dp, dv, dtheta, dba, dbg]
Factors     : prior / marginalisation prior        (on the oldest node)
              IMU preintegration (Forster et al.)  (consecutive keyframes, 9-dof, bias-corrected first order)
              bias random walk                     (consecutive keyframes, 6-dof)
              VO relative pose                     (consecutive keyframes, 6-dof, Huber)
              absolute pose                        (any node in the window, 6-dof, Huber) -> delayed fixes are
                                                   simply attached to the node they were captured at
Solver      : Gauss-Newton on the window, analytic Jacobians on the manifold, Schur-complement marginalisation
              of the node leaving the window (its linearisation is frozen in the prior, like FEJ).
"""
import numpy as np

from geometry import I3, skew, so3_exp, so3_log, jr, jr_inv

GRAV = np.array([0.0, 0.0, -9.80665])


# ---------------------------------------------------------------------------------------------- node
class Node:
    __slots__ = ("t", "p", "v", "R", "ba", "bg", "fid")

    def __init__(self, t, p, v, R, ba, bg, fid):
        self.t, self.p, self.v, self.R, self.ba, self.bg, self.fid = t, p, v, R, ba, bg, fid

    def copy(self):
        return Node(self.t, self.p.copy(), self.v.copy(), self.R.copy(), self.ba.copy(), self.bg.copy(), self.fid)

    def plus(self, d):
        return Node(self.t, self.p + d[0:3], self.v + d[3:6], self.R @ so3_exp(d[6:9]),
                    self.ba + d[9:12], self.bg + d[12:15], self.fid)

    def minus(self, o):
        """self (-) o in the tangent space of o."""
        return np.concatenate([self.p - o.p, self.v - o.v, so3_log(o.R.T @ self.R), self.ba - o.ba, self.bg - o.bg])

    def T(self):
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = self.R, self.p
        return M


# ---------------------------------------------------------------------------------------------- preintegration
class Preint:
    def __init__(self, ba, bg, sa, sg):
        self.ba0, self.bg0 = ba.copy(), bg.copy()
        self.sa2, self.sg2 = sa ** 2, sg ** 2
        self.dR, self.dv, self.dp, self.dt = I3.copy(), np.zeros(3), np.zeros(3), 0.0
        self.Sig = np.zeros((9, 9))            # [theta, v, p]
        self.dR_dbg = np.zeros((3, 3))
        self.dv_dba, self.dv_dbg = np.zeros((3, 3)), np.zeros((3, 3))
        self.dp_dba, self.dp_dbg = np.zeros((3, 3)), np.zeros((3, 3))

    def add(self, f, w, dt):
        if dt <= 0:
            return
        a = f - self.ba0
        om = w - self.bg0
        dRk = so3_exp(om * dt)
        Ra = self.dR
        A = np.eye(9)
        A[0:3, 0:3] = dRk.T
        A[3:6, 0:3] = -Ra @ skew(a) * dt
        A[6:9, 0:3] = -0.5 * Ra @ skew(a) * dt * dt
        A[6:9, 3:6] = I3 * dt
        Bg = np.zeros((9, 3)); Bg[0:3] = I3 * dt
        Ba = np.zeros((9, 3)); Ba[3:6] = Ra * dt; Ba[6:9] = 0.5 * Ra * dt * dt
        self.Sig = A @ self.Sig @ A.T + Bg @ Bg.T * (self.sg2 / dt) + Ba @ Ba.T * (self.sa2 / dt)
        # bias Jacobians (use quantities BEFORE this step)
        self.dp_dba = self.dp_dba + self.dv_dba * dt - 0.5 * Ra * dt * dt
        self.dp_dbg = self.dp_dbg + self.dv_dbg * dt - 0.5 * Ra @ skew(a) @ self.dR_dbg * dt * dt
        self.dv_dba = self.dv_dba - Ra * dt
        self.dv_dbg = self.dv_dbg - Ra @ skew(a) @ self.dR_dbg * dt
        self.dR_dbg = dRk.T @ self.dR_dbg - I3 * dt
        # mean
        self.dp = self.dp + self.dv * dt + 0.5 * Ra @ a * dt * dt
        self.dv = self.dv + Ra @ a * dt
        self.dR = Ra @ dRk
        self.dt += dt

    def predict(self, n):
        """Initial guess for the next node from node n."""
        T = self.dt
        return (n.p + n.v * T + 0.5 * GRAV * T * T + n.R @ self.dp, n.v + GRAV * T + n.R @ self.dv, n.R @ self.dR)


# ---------------------------------------------------------------------------------------------- factors
class Factor:
    robust_k = None

    def __init__(self, nodes, info):
        self.nodes = nodes          # indices into the window list (resolved by node fid)
        self.info = info

    def residual(self, xs):
        raise NotImplementedError


class ImuFactor(Factor):
    def __init__(self, i, j, pre):
        super().__init__((i, j), np.linalg.inv(pre.Sig + 1e-12 * np.eye(9)))
        self.pre = pre

    def residual(self, xs):
        a, b = xs
        pr = self.pre
        dbg = a.bg - pr.bg0
        dba = a.ba - pr.ba0
        dR = pr.dR @ so3_exp(pr.dR_dbg @ dbg)
        dv = pr.dv + pr.dv_dba @ dba + pr.dv_dbg @ dbg
        dp = pr.dp + pr.dp_dba @ dba + pr.dp_dbg @ dbg
        T = pr.dt
        rR = so3_log(dR.T @ a.R.T @ b.R)
        rv = a.R.T @ (b.v - a.v - GRAV * T) - dv
        rp = a.R.T @ (b.p - a.p - a.v * T - 0.5 * GRAV * T * T) - dp
        return np.concatenate([rR, rv, rp])

    def jac(self, xs):
        a, b = xs
        pr = self.pre
        T = pr.dt
        phi_b = pr.dR_dbg @ (a.bg - pr.bg0)
        dR = pr.dR @ so3_exp(phi_b)
        rR = so3_log(dR.T @ a.R.T @ b.R)
        Ji = jr_inv(rR)
        xv = a.R.T @ (b.v - a.v - GRAV * T)
        xp = a.R.T @ (b.p - a.p - a.v * T - 0.5 * GRAV * T * T)
        J = np.zeros((9, 30))
        # rows 0:3 rR, 3:6 rv, 6:9 rp ; cols node a: p0 v3 th6 ba9 bg12 ; node b: +15
        J[0:3, 6:9] = -Ji @ b.R.T @ a.R
        J[0:3, 21:24] = Ji
        J[0:3, 12:15] = -Ji @ so3_exp(rR).T @ jr(phi_b) @ pr.dR_dbg
        J[3:6, 6:9] = skew(xv)
        J[3:6, 3:6] = -a.R.T
        J[3:6, 18:21] = a.R.T
        J[3:6, 9:12] = -pr.dv_dba
        J[3:6, 12:15] = -pr.dv_dbg
        J[6:9, 6:9] = skew(xp)
        J[6:9, 0:3] = -a.R.T
        J[6:9, 15:18] = a.R.T
        J[6:9, 3:6] = -a.R.T * T
        J[6:9, 9:12] = -pr.dp_dba
        J[6:9, 12:15] = -pr.dp_dbg
        return J


class BiasFactor(Factor):
    def __init__(self, i, j, dt, sba, sbg):
        super().__init__((i, j), np.diag([1 / (sba ** 2 * dt)] * 3 + [1 / (sbg ** 2 * dt)] * 3))

    def residual(self, xs):
        a, b = xs
        return np.concatenate([b.ba - a.ba, b.bg - a.bg])

    def jac(self, xs):
        J = np.zeros((6, 30))
        J[0:3, 9:12] = -I3; J[3:6, 12:15] = -I3
        J[0:3, 24:27] = I3; J[3:6, 27:30] = I3
        return J


class RelPoseFactor(Factor):
    robust_k = 3.0

    def __init__(self, i, j, D, cov):
        super().__init__((i, j), np.linalg.inv(cov))
        self.D = D

    def residual(self, xs):
        a, b = xs
        return np.concatenate([self.D[:3, 3] - a.R.T @ (b.p - a.p), so3_log(self.D[:3, :3].T @ a.R.T @ b.R)])

    def jac(self, xs):
        a, b = xs
        u = a.R.T @ (b.p - a.p)
        rth = so3_log(self.D[:3, :3].T @ a.R.T @ b.R)
        Ji = jr_inv(rth)
        J = np.zeros((6, 30))
        J[0:3, 0:3] = a.R.T
        J[0:3, 6:9] = -skew(u)
        J[0:3, 15:18] = -a.R.T
        J[3:6, 6:9] = -Ji @ b.R.T @ a.R
        J[3:6, 21:24] = Ji
        return J


class AbsPoseFactor(Factor):
    robust_k = 3.0

    def __init__(self, i, A, cov):
        super().__init__((i,), np.linalg.inv(cov))
        self.A = A

    def residual(self, xs):
        (a,) = xs
        return np.concatenate([self.A[:3, 3] - a.p, so3_log(a.R.T @ self.A[:3, :3])])

    def jac(self, xs):
        (a,) = xs
        E = a.R.T @ self.A[:3, :3]
        J = np.zeros((6, 15))
        J[0:3, 0:3] = -I3
        J[3:6, 6:9] = -jr_inv(so3_log(E)) @ E.T
        return J


# ---------------------------------------------------------------------------------------------- smoother
class FixedLagSmoother:
    def __init__(self, node0, prior_var, window=10, iters=3, sa=0.0028, sg=0.00016, sba=0.00086, sbg=0.000022,
                 robust=True):
        self.win = [node0]
        self.window, self.iters = window, iters
        self.sa, self.sg, self.sba, self.sbg = sa, sg, sba, sbg
        self.robust = robust
        self.factors = []
        self.prior_H = np.diag(np.concatenate([np.full(3, 1 / v) for v in prior_var]))
        self.prior_g = np.zeros(15)
        self.prior_lin = node0.copy()
        self.pre = Preint(node0.ba, node0.bg, sa, sg)
        self.marginalised = []          # (fid, t, T) smoothed poses leaving the window
        self.stats = dict(vo_down=0, abs_down=0, vo_chi=[], abs_chi=[])

    # --- building ------------------------------------------------------------------------------
    def add_imu(self, f, w, dt):
        self.pre.add(f, w, dt)

    def add_node(self, t, fid):
        last = self.win[-1]
        p, v, R = self.pre.predict(last)
        n = Node(t, p, v, R, last.ba.copy(), last.bg.copy(), fid)
        i, j = last.fid, fid
        self.factors.append(ImuFactor(i, j, self.pre))
        self.factors.append(BiasFactor(i, j, max(self.pre.dt, 1e-3), self.sba, self.sbg))
        self.win.append(n)
        self.pre = Preint(n.ba, n.bg, self.sa, self.sg)
        return n

    def add_rel(self, fid_i, fid_j, D, cov):
        self.factors.append(RelPoseFactor(fid_i, fid_j, D, cov))

    def add_abs(self, fid, A, cov):
        if any(n.fid == fid for n in self.win):
            self.factors.append(AbsPoseFactor(fid, A, cov))
            return True
        return False

    # --- solving -------------------------------------------------------------------------------
    def _linearize(self, fac, nodes, eps=1e-6):
        r0 = fac.residual(nodes)
        if hasattr(fac, "jac") and not getattr(self, "numeric_only", False):
            J = fac.jac(nodes)
        else:
            J = self._numjac(fac, nodes, len(r0), eps)
        W = fac.info
        chi = float(r0 @ W @ r0)
        if self.robust and fac.robust_k is not None:
            dn = np.sqrt(chi)
            if dn > fac.robust_k:
                W = W * (fac.robust_k / dn)
        return r0, J, W, chi

    def _numjac(self, fac, nodes, m, eps):
        J = np.zeros((m, 15 * len(nodes)))
        for a in range(len(nodes)):
            for k in range(15):
                d = np.zeros(15)
                d[k] = eps
                xp = list(nodes); xp[a] = nodes[a].plus(d)
                xm = list(nodes); xm[a] = nodes[a].plus(-d)
                J[:, 15 * a + k] = (fac.residual(xp) - fac.residual(xm)) / (2 * eps)
        return J

    def _build(self, idx_of):
        n = 15 * len(self.win)
        H = np.zeros((n, n))
        g = np.zeros(n)
        # prior on the oldest node
        d = self.win[0].minus(self.prior_lin)
        H[0:15, 0:15] += self.prior_H
        g[0:15] += self.prior_g + self.prior_H @ d
        for fac in self.factors:
            nodes = [self.win[idx_of[f]] for f in fac.nodes]
            r, J, W, _ = self._linearize(fac, nodes)
            sl = [slice(15 * idx_of[f], 15 * idx_of[f] + 15) for f in fac.nodes]
            JW = J.T @ W
            for a, sa_ in enumerate(sl):
                g[sa_] += JW[15 * a:15 * a + 15] @ r
                for b, sb_ in enumerate(sl):
                    H[sa_, sb_] += JW[15 * a:15 * a + 15] @ J[:, 15 * b:15 * b + 15]
        return H, g

    def optimize(self):
        idx_of = {n.fid: k for k, n in enumerate(self.win)}
        for _ in range(self.iters):
            H, g = self._build(idx_of)
            dx = -np.linalg.solve(H + 1e-9 * np.eye(len(g)), g)
            self.win = [n.plus(dx[15 * k:15 * k + 15]) for k, n in enumerate(self.win)]
            if np.linalg.norm(dx) < 1e-6:
                break
        if len(self.win) > self.window:
            self._marginalize()

    def _marginalize(self):
        n0, n1 = self.win[0], self.win[1]
        idx_of = {n0.fid: 0, n1.fid: 1}
        H = np.zeros((30, 30))
        g = np.zeros(30)
        d = n0.minus(self.prior_lin)
        H[0:15, 0:15] += self.prior_H
        g[0:15] += self.prior_g + self.prior_H @ d
        keep = []
        for fac in self.factors:
            if n0.fid not in fac.nodes:
                keep.append(fac)
                continue
            nodes = [[n0, n1][idx_of[f]] for f in fac.nodes]
            r, J, W, chi = self._linearize(fac, nodes)
            if isinstance(fac, RelPoseFactor):
                self.stats["vo_chi"].append(chi)
            if isinstance(fac, AbsPoseFactor):
                self.stats["abs_chi"].append(chi)
            sl = [slice(15 * idx_of[f], 15 * idx_of[f] + 15) for f in fac.nodes]
            JW = J.T @ W
            for a, sa_ in enumerate(sl):
                g[sa_] += JW[15 * a:15 * a + 15] @ r
                for b, sb_ in enumerate(sl):
                    H[sa_, sb_] += JW[15 * a:15 * a + 15] @ J[:, 15 * b:15 * b + 15]
        H00 = H[0:15, 0:15] + 1e-9 * np.eye(15)
        K = H[15:, 0:15] @ np.linalg.inv(H00)
        self.prior_H = H[15:, 15:] - K @ H[0:15, 15:]
        self.prior_H = 0.5 * (self.prior_H + self.prior_H.T)
        self.prior_g = g[15:] - K @ g[0:15]
        self.prior_lin = n1.copy()
        self.factors = keep
        self.marginalised.append((n0.fid, n0.t, n0.T()))
        self.win = self.win[1:]

    def latest(self):
        return self.win[-1]
