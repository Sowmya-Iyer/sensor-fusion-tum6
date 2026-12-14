"""Fail-operational supervision of the fused pose: input checks, sensor health, fault isolation, mode ladder.

  FULL ............ IMU + VO + absolute fixes all healthy
  DEGRADED ........ one aiding source lost, or a fault is suspected but not yet isolated
  DEAD_RECKONING .. no aiding source left; IMU only, for at most dr_max_s
  CONTROLLED_STOP . IMU failed, dead-reckoning budget spent, position bound too large, or a fault that
                    cannot be isolated. Left only after an absolute fix has re-localised the filter.

Downgrades are immediate. Upgrades wait until the better mode has been continuously justified for
recover_hold_s (hysteresis, no mode chatter).

Checks, per sensor (IMU, VO, ABS = absolute pose fix):
  1. Input gate     : stamp monotonic, not in the future, not stale; frozen output (identical messages).
  2. Innovation gate: chi-square test on each VO / ABS update (hard reject); Huber weighting inside the gate.
  3. Channel health : timeout since last good message; VO rejection rate; ABS consecutive rejections.
  4. Bias test      : mean of the whitened VO translation innovations over 2 s. A drifting mean means VO or
                      the IMU biases are wrong; the two cannot be told apart from VO alone (re-learning the IMU
                      bias can absorb a VO scale error too), so:
                        - suspect both: re-open the IMU bias covariance so the filter can re-learn a bias shift;
                        - referee with the first absolute fix >= 1 s later: roll the filter back to before the
                          onset and replay the window twice, (a) with VO and the bias covariance re-opened,
                          (b) without VO. The replay whose prediction explains the fix better (lower NIS) is
                          kept: (a) = IMU bias shift, re-learned; (b) = VO fault, VO excluded for 5 s;
                        - no referee within conflict_max_s -> CONTROLLED_STOP (fault cannot be isolated).
  5. ABS step/offset: a live absolute source whose rejected fixes move together with the filter has stepped
                      (constant offset), provided the filter has been FULL for trust_hold_s. It is latched out:
                      its own covariance growth must not let it back in. The same pattern after a gap in the fix
                      stream or soon after another fault means the FILTER drifted -> re-localise.
  4b. Probation     : condemned VO, once its exclusion ends, is shadow-tested (innovations against the IMU + ABS
                      filter, nothing fused) for one bias window before it is fused again.
  6. IMU            : timeout, frozen, stamp faults, bias beyond spec (by 3 sigma), bias-estimate jump. While
                      the IMU is failed the filter is frozen (no propagation on stale samples, no updates that
                      would corrupt the bias estimates); when it returns, position / velocity uncertainty is
                      re-opened and the mode stays CONTROLLED_STOP until an absolute fix re-localises.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

FULL, DEGRADED, DEAD_RECKONING, CONTROLLED_STOP = 0, 1, 2, 3
MODE_NAMES = ["FULL", "DEGRADED", "DEAD_RECKONING", "CONTROLLED_STOP"]
OK, SUSPECT, FAILED = 0, 1, 2
STATE_NAMES = ["OK", "SUSPECT", "FAILED"]


@dataclass
class FailOpConfig:
    # input gate
    imu_timeout: float = 0.05        # s without an accepted IMU sample (10 samples at 200 Hz)
    vo_timeout: float = 0.30         # s without a VO message (6 frames at 20 Hz)
    abs_timeout: float = 5.0         # s without an accepted absolute fix (nominal period 2 s)
    future_tol: float = 0.02         # s a stamp may lead the receive clock
    imu_max_age: float = 0.05        # s a stamp may lag the receive clock
    vo_max_age: float = 0.10
    abs_max_age: float = 0.50
    imu_frozen_n: int = 5            # identical consecutive raw 6-axis samples
    vo_frozen_n: int = 2             # identical consecutive displacements
    abs_frozen_n: int = 2            # identical consecutive fixes
    # innovation gate
    gate_vo: float = 22.46           # chi2(6) 99.9 %
    gate_abs: float = 22.46
    huber_k: float = 3.0
    vo_reject_window: int = 10       # VO failed if >= vo_reject_frac of the last N updates were gated out
    vo_reject_frac: float = 0.5
    abs_reject_consec: int = 2       # ABS failed after N consecutive gated-out fixes
    step_consistency: float = 0.30   # m: rejected fixes "move with the filter" if their deltas agree this well
    trust_hold_s: float = 10.0       # filter must have been FULL this long before a fix disagreement is blamed on ABS
    # VO / IMU bias test (thresholds from the fault-free run, see failop_calibration.json)
    bias_test_n: int = 40            # VO updates (2 s)
    vo_trans_bias: float = 9.0       # fault-free max 7.6 (failop_calibration.json)
    conflict_referee_delay: float = 1.0   # s the IMU hypothesis gets to re-learn the bias before a fix referees
    conflict_max_s: float = 5.0
    vo_exclude_s: float = 5.0        # condemned VO stays out this long, then a shadow probation (2 s unbiased)
    reopen_sigma_bg: float = 0.05    # rad/s   bias covariance re-opened to these on an IMU suspicion
    reopen_sigma_ba: float = 0.5     # m/s^2
    rollback_s: float = 2.5          # how far back a condemned source is removed (>= bias test window)
    # IMU
    warmup_s: float = 5.0            # bias-estimate jump test off while the filter converges
    bias_window_s: float = 2.0
    gyro_bias_jump: float = 0.06     # rad/s movement of the bias ESTIMATE in bias_window_s (fault-free max 0.039)
    accel_bias_jump: float = 0.45    # m/s^2 (fault-free max 0.32)
    gyro_bias_max: float = 0.20      # rad/s, sensor spec (BMI160 +-10 deg/s)
    accel_bias_max: float = 1.00     # m/s^2
    imu_suspect_s: float = 3.0
    settle_frac: float = 0.75        # after a bias shift: suspect until the estimate moves < 0.75 x jump threshold
    # mode ladder
    recover_hold_s: float = 1.0
    dr_max_s: float = 2.0
    sigma_pos_stop: float = 0.5      # m: kappa * 1-sigma position bound that forces a stop
    kappa: float = 1.2               # covariance over-bounding factor: fault-free p99.9 of err/sigma = 3.33 -> 1.11


class Channel:
    """Health bookkeeping for one sensor stream."""

    def __init__(self, name, timeout):
        self.name, self.timeout = name, timeout
        self.last_stamp = None          # last stamp that passed the monotonic check
        self.last_msg_t = None          # receive time of the last message that passed the input gate
        self.prev_msg_t = None          # ... and of the one before it (gap detection)
        self.last_good_t = None         # receive time of the last fully accepted message
        self.prev_value = None
        self.frozen_count = 0
        self.frozen = False
        self.results = deque(maxlen=64)  # (t, accepted, nis)
        self.z = deque(maxlen=200)       # whitened innovations of accepted updates
        self.r = deque(maxlen=200)       # raw innovations (contamination estimate)
        self.consec_reject = 0
        self.counts = dict(nonmonotonic=0, future=0, stale=0, frozen=0, gated=0, accepted=0)

    def input_gate(self, stamp, t_rx, max_age, future_tol, value=None, frozen_n=None):
        """None if the message passes, else the reason it was dropped."""
        if self.last_stamp is not None and stamp <= self.last_stamp:
            self.counts["nonmonotonic"] += 1
            return "nonmonotonic"
        if stamp > t_rx + future_tol:
            self.counts["future"] += 1
            return "future"
        if stamp < t_rx - max_age:
            self.counts["stale"] += 1
            return "stale"
        self.last_stamp = stamp
        if value is not None and frozen_n is not None:
            if self.prev_value is not None and np.array_equal(value, self.prev_value):
                self.frozen_count += 1
            else:
                self.frozen_count = 0
                self.frozen = False
            self.prev_value = np.array(value, copy=True)
            if self.frozen_count + 1 >= frozen_n:
                self.frozen = True
                self.counts["frozen"] += 1
                return "frozen"
        self.prev_msg_t, self.last_msg_t = self.last_msg_t, t_rx
        return None

    def record(self, t, accepted, nis=None, innov=None):
        self.results.append((t, accepted, nis))
        if accepted:
            self.consec_reject = 0
            self.last_good_t = t
            self.counts["accepted"] += 1
            if innov is not None:
                self.shadow(innov)
        else:
            self.consec_reject += 1
            self.counts["gated"] += 1

    def shadow(self, innov):
        r, S = innov
        self.z.append(np.linalg.solve(np.linalg.cholesky(S), r))
        self.r.append(np.array(r, copy=True))

    def accept_without_update(self, t):
        """Message passed the input gate and is used without an innovation test (IMU samples)."""
        self.last_good_t = t
        self.counts["accepted"] += 1

    def bias_stat(self, n, comps=slice(None)):
        """max over components of sqrt(n) * |mean of the last n whitened innovations|; ~|N(0,1)| if unbiased."""
        if len(self.z) < n:
            return 0.0
        Z = np.array(list(self.z)[-n:])[:, comps]
        return float(np.abs(np.sqrt(n) * Z.mean(0)).max())

    def reject_fraction(self, n):
        r = list(self.results)[-n:]
        return 0.0 if not r else sum(1 for x in r if not x[1]) / len(r)

    def timed_out(self, t):
        return self.last_good_t is None or t - self.last_good_t > self.timeout


class HealthMonitor:
    def __init__(self, cfg: FailOpConfig, t0, use_abs=True):
        self.cfg = cfg
        self.t0 = t0
        self.use_abs = use_abs
        self.imu = Channel("imu", cfg.imu_timeout)
        self.vo = Channel("vo", cfg.vo_timeout)
        self.abs = Channel("abs", cfg.abs_timeout)
        for ch in (self.imu, self.abs):
            ch.last_good_t = t0
        self.vo.last_msg_t = t0
        self.mode = FULL
        self.candidate, self.candidate_since = FULL, t0
        self.dr_since = None
        self.need_reloc = False
        self.imu_suspect_until = -np.inf
        self.bias_hist = deque()               # (t, bg, ba)
        self.state = dict(imu=OK, vo=OK, abs=OK)
        self.reasons = []                      # (t, text): every state change, for the logs
        self.rejected_fixes = deque(maxlen=8)  # (t, fix position, filter position)
        self.reacquiring = False
        self.abs_latched = False
        self.conflict_since = None             # VO / IMU inconsistency under investigation
        self.vo_excluded_until = -np.inf
        self.vo_probation = False
        self.last_non_full_t = t0 - 1e9
        self.imu_settling = False
        self.unisolated = False
        self.last_bias = 0.0

    def log(self, t, text):
        self.reasons.append((t, text))

    # --------------------------------------------------------------------------------- queries for the replay
    def imu_ok(self, t):
        return not self.imu.frozen and not self.imu.timed_out(t)

    def vo_usable(self, t):
        """True if VO may be fused; 'shadow' if it is on probation (innovations tested, not fused)."""
        if t < self.vo_excluded_until:
            return False
        if self.vo_probation:
            return "shadow"
        return True

    # --------------------------------------------------------------------------------- per-sensor states
    def _imu_state(self, t, f):
        c = self.cfg
        if self.imu.frozen:
            return FAILED, "frozen"
        if self.imu.timed_out(t):
            return FAILED, "timeout"
        sd = np.sqrt(np.maximum(np.diag(f.P)[9:15], 0.0))
        if (np.any(np.abs(f.bg) - 3 * sd[3:] > c.gyro_bias_max) or
                np.any(np.abs(f.ba) - 3 * sd[:3] > c.accel_bias_max)):
            return FAILED, "bias beyond spec (3 sigma)"
        if t < self.imu_suspect_until or self.conflict_since is not None:
            return SUSPECT, "bias shift suspected"
        if self.imu_settling:
            return SUSPECT, "bias re-estimate settling"
        return OK, ""

    def _vo_state(self, t):
        c = self.cfg
        if t < self.vo_excluded_until:
            return FAILED, "excluded (condemned by bias test)"
        if self.vo_probation:
            return FAILED, "probation (shadow innovation test)"
        if self.vo.frozen:
            return FAILED, "frozen"
        if self.vo.last_msg_t is None or t - self.vo.last_msg_t > c.vo_timeout:
            return FAILED, "timeout"
        if len(self.vo.results) >= c.vo_reject_window and self.vo.reject_fraction(c.vo_reject_window) >= c.vo_reject_frac:
            return FAILED, "chi2 rejections"
        if self.conflict_since is not None:
            return SUSPECT, "translation innovation biased"
        return OK, ""

    def _abs_state(self, t):
        c = self.cfg
        if not self.use_abs:
            return FAILED, "disabled"
        if self.abs_latched:
            return FAILED, "latched (step / offset)"
        if self.abs.frozen:
            return FAILED, "frozen"
        if self.abs.timed_out(t):
            return FAILED, "timeout"
        if self.abs.consec_reject >= c.abs_reject_consec:
            return FAILED, "chi2 rejections"
        return OK, ""

    # --------------------------------------------------------------------------------- IMU bias-estimate jump
    def check_bias_jump(self, t, f):
        c = self.cfg
        self.bias_hist.append((t, f.bg.copy(), f.ba.copy()))
        while self.bias_hist and t - self.bias_hist[0][0] > c.bias_window_s:
            self.bias_hist.popleft()
        if t - self.t0 < c.warmup_s or self.conflict_since is not None:
            return
        if self.imu_settling and t >= self.imu_suspect_until and t - self.bias_hist[0][0] > 0.9 * c.bias_window_s:
            dbg = np.abs(f.bg - self.bias_hist[0][1]).max()
            dba = np.abs(f.ba - self.bias_hist[0][2]).max()
            if dbg < c.settle_frac * c.gyro_bias_jump and dba < c.settle_frac * c.accel_bias_jump:
                self.imu_settling = False
                self.log(t, f"IMU bias re-estimate settled (moved {dbg:.3f} rad/s, {dba:.2f} m/s^2 in 2 s)")
            return
        if len(self.bias_hist) > 1 and t - self.bias_hist[0][0] > 0.5 * c.bias_window_s:
            dbg = np.abs(f.bg - self.bias_hist[0][1]).max()
            dba = np.abs(f.ba - self.bias_hist[0][2]).max()
            why = (f"gyro bias estimate moved {dbg:.3f} rad/s" if dbg > c.gyro_bias_jump else
                   f"accel bias estimate moved {dba:.2f} m/s^2" if dba > c.accel_bias_jump else None)
            if why:
                if t >= self.imu_suspect_until:
                    self.log(t, "IMU suspect: " + why)
                self.imu_suspect_until = t + c.imu_suspect_s

    # --------------------------------------------------------------------------------- VO / IMU conflict
    def contamination(self):
        """Norm of the summed VO translation innovations over the bias window: how far the biased VO stream can
        have pulled the position before the test fired (used to inflate the position covariance)."""
        n = self.cfg.bias_test_n
        if len(self.vo.r) < n:
            return 0.0
        return float(np.linalg.norm(np.sum(np.array(list(self.vo.r)[-n:])[:, :3], 0)))

    def after_vo_shadow(self, t):
        """Probation: VO innovations against the IMU + ABS filter, not fused. Returns 'readmit', 'recondemn', None."""
        c = self.cfg
        if len(self.vo.z) < c.bias_test_n:
            return None
        self.last_bias = self.vo.bias_stat(c.bias_test_n, slice(0, 3))
        self.vo.z.clear()
        self.vo.r.clear()
        if self.last_bias > c.vo_trans_bias:
            self.log(t, f"VO probation failed (innovation mean {self.last_bias:.1f} sigma) -> excluded again")
            self.vo_excluded_until = t + c.vo_exclude_s
            return "recondemn"
        self.log(t, f"VO probation passed (innovation mean {self.last_bias:.1f} sigma) -> VO re-admitted")
        self.vo_probation = False
        self.vo.results.clear()
        return "readmit"

    def after_vo_update(self, t, f):
        """Returns 'conflict' when a VO-vs-IMU inconsistency opens (caller re-opens the bias covariance)."""
        c = self.cfg
        self.last_bias = self.vo.bias_stat(c.bias_test_n, slice(0, 3))
        if self.conflict_since is None and self.last_bias > c.vo_trans_bias:
            self.conflict_since = t
            self.log(t, f"VO/IMU conflict: VO translation innovation mean {self.last_bias:.1f} sigma "
                        f"-> suspect VO and IMU bias, re-open bias covariance, wait for a referee fix")
            return "conflict"
        return None

    def referee_due(self, t):
        return self.conflict_since is not None and t - self.conflict_since >= self.cfg.conflict_referee_delay

    def referee(self, t, nis_imu_hyp, nis_vo_hyp):
        """An absolute fix arrived during a VO/IMU conflict. The caller replayed the window since before the
        onset under both hypotheses and applied the fix to each:
            H_imu: VO kept, IMU bias covariance re-opened from the start of the window
            H_vo : VO excluded, IMU as it was
        The hypothesis that explains the fix better wins. Returns 'imu_bias', 'condemn_vo' or None."""
        c = self.cfg
        best = min(nis_imu_hyp, nis_vo_hyp)
        if best > c.gate_abs:
            self.log(t, f"referee inconclusive (fix NIS {nis_imu_hyp:.0f} with VO, {nis_vo_hyp:.0f} without)")
            return None
        self.conflict_since = None
        self.vo.z.clear()
        if nis_imu_hyp <= nis_vo_hyp:
            self.log(t, f"referee: IMU bias shift (fix NIS {nis_imu_hyp:.1f} with VO + re-learned bias vs "
                        f"{nis_vo_hyp:.1f} without VO) -> VO kept")
            self.imu_suspect_until = t + c.imu_suspect_s
            self.imu_settling = True
            return "imu_bias"
        self.log(t, f"referee: VO fault (fix NIS {nis_vo_hyp:.1f} without VO vs {nis_imu_hyp:.1f} with VO) "
                    f"-> VO excluded for {c.vo_exclude_s:g} s")
        self.vo_excluded_until = t + c.vo_exclude_s
        self.vo_probation = True
        self.vo.results.clear()
        self.vo.r.clear()
        return "condemn_vo"

    # --------------------------------------------------------------------------------- ABS step / reacquisition
    def abs_rejected(self, t, A, f):
        """A fix failed the chi-square gate. Returns 'relocalise', 'latch' or None."""
        c = self.cfg
        if self.abs.consec_reject == 1:
            gap = self.abs.prev_msg_t is None or t - self.abs.prev_msg_t > c.abs_timeout
            recent_fault = t - self.last_non_full_t < c.trust_hold_s
            self.reacquiring = gap or self.need_reloc or recent_fault
            self.rejected_fixes.clear()
        self.rejected_fixes.append((t, A[:3, 3].copy(), f.p.copy()))
        n = c.abs_reject_consec
        if self.abs.consec_reject < n:
            return None
        r = list(self.rejected_fixes)[-n:]
        moves_with_filter = all(np.linalg.norm((r[k][1] - r[k - 1][1]) - (r[k][2] - r[k - 1][2])) < c.step_consistency
                                for k in range(1, n))
        if not moves_with_filter:
            return None                              # scattered outliers: keep rejecting, recover when they stop
        if self.reacquiring:
            if self.state["vo"] == OK and self.state["imu"] == OK:
                return "relocalise"                  # filter drifted while the fixes were away
            return None
        if not self.abs_latched:
            self.abs_latched = True
            self.log(t, "ABS latched: live source stepped to a self-consistent offset")
        return "latch"

    def relocalised(self, t):
        self.need_reloc = False
        self.abs.consec_reject = 0
        self.rejected_fixes.clear()
        self.log(t, "re-localised from absolute fix")

    # --------------------------------------------------------------------------------- mode ladder
    def update_mode(self, t, f):
        c = self.cfg
        (si, ri), (sv, rv), (sa, ra) = self._imu_state(t, f), self._vo_state(t), self._abs_state(t)
        for name, s, r in (("imu", si, ri), ("vo", sv, rv), ("abs", sa, ra)):
            if s != self.state[name]:
                self.log(t, f"{name} -> {STATE_NAMES[s]} {r}".rstrip())
            self.state[name] = s
        if self.conflict_since is not None and t - self.conflict_since > c.conflict_max_s and not self.unisolated:
            self.unisolated = True
            self.log(t, "VO/IMU conflict not isolated in time")
        if self.conflict_since is None:
            self.unisolated = False
        sig = c.kappa * float(np.sqrt(max(np.linalg.eigvalsh(f.P[0:3, 0:3]).max(), 0.0)))
        finite = bool(np.all(np.isfinite(f.p)) and np.all(np.isfinite(f.P)))
        aiding = (sv == OK) + (sa == OK)
        why = None
        if si == FAILED or not finite or self.unisolated:
            target, why = CONTROLLED_STOP, ("imu " + ri if si == FAILED else "conflict not isolated" if finite
                                            else "non-finite state")
        elif aiding == 0 and sv != SUSPECT:
            target = DEAD_RECKONING
        elif aiding == 2 and si == OK:
            target = FULL
        else:
            target = DEGRADED
        if target == DEAD_RECKONING:
            if self.dr_since is None:
                self.dr_since = t
            if t - self.dr_since > c.dr_max_s:
                target, why = CONTROLLED_STOP, "dead-reckoning budget spent"
        else:
            self.dr_since = None
        if target < CONTROLLED_STOP and sig > c.sigma_pos_stop:
            target, why = CONTROLLED_STOP, f"position bound {sig:.2f} m"
        if self.mode == CONTROLLED_STOP and self.need_reloc and target < CONTROLLED_STOP:
            target, why = CONTROLLED_STOP, None      # stay stopped until an absolute fix re-localises

        if self.mode != FULL or target != FULL:
            self.last_non_full_t = t
        if target > self.mode:                       # downgrade: immediate
            if why is None:
                why = "; ".join(f"{n} {r}" for n, s, r in (("imu", si, ri), ("vo", sv, rv), ("abs", sa, ra)) if s)
            self._set(t, target, why)
            self.candidate, self.candidate_since = target, t
        elif target < self.mode:                     # upgrade: only after the hold time
            if self.candidate != target:
                self.candidate, self.candidate_since = target, t
            if t - self.candidate_since >= c.recover_hold_s:
                self._set(t, target, "recovered")
        else:
            self.candidate, self.candidate_since = target, t
        return self.mode

    def _set(self, t, mode, why):
        if mode >= DEAD_RECKONING:
            self.need_reloc = True
        self.log(t, f"mode {MODE_NAMES[self.mode]} -> {MODE_NAMES[mode]} ({why})")
        self.mode = mode
