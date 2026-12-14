"""Deterministic fault injection into recorded sensor streams (no random numbers, so the C++ port injects
bit-identical faults).

Streams
  imu : dict(t_rx[N], stamp[N], acc[N,3], gyr[N,3])            receive time, header stamp, raw sample
  vo  : list of dict(t_rx, stamp, src_stamp, D)                  one message per successful VO frame
  abs : list of dict(t_rx, stamp, A)                             absolute pose fixes

Fault kinds (window [t0, t1) in seconds from the start of the run, t1 = inf -> persistent)
  imu  : dropout | frozen | bias (acc=[3], gyr=[3]) | stamp_backward (every=N, delta=s; delta > sample period -> out of order) | stamp_jump (offset=s)
  vo   : dropout | frozen | scale (s=factor on translation) | stamp_delay (delta=s)
  abs  : dropout | frozen | outlier (offset=m, alternating sign on x) | stale (delta=s) | offset (xyz=[3])
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Fault:
    sensor: str
    kind: str
    t0: float
    t1: float = np.inf
    params: dict = field(default_factory=dict)

    def label(self):
        p = ", ".join(f"{k}={v}" for k, v in self.params.items())
        end = "end" if np.isinf(self.t1) else f"{self.t1:g}s"
        return f"{self.sensor} {self.kind} [{self.t0:g}s, {end})" + (f" {p}" if p else "")


def inject(imu, vo, abs_, faults, t_start):
    imu = {k: np.array(v, copy=True) for k, v in imu.items()}
    vo = [dict(m) for m in vo]
    abs_ = [dict(m) for m in abs_]
    for f in faults:
        a, b = t_start + f.t0, t_start + f.t1
        if f.sensor == "imu":
            imu = _imu(imu, f, a, b)
        elif f.sensor == "vo":
            vo = _vo(vo, f, a, b)
        elif f.sensor == "abs":
            abs_ = _abs(abs_, f, a, b)
        else:
            raise ValueError(f.sensor)
    return imu, vo, abs_


def _imu(imu, f, a, b):
    t = imu["t_rx"]
    w = (t >= a) & (t < b)
    if f.kind == "dropout":
        keep = ~w
        return {k: v[keep] for k, v in imu.items()}
    if f.kind == "frozen":
        idx = np.flatnonzero(w)
        if len(idx) and idx[0] > 0:
            imu["acc"][idx] = imu["acc"][idx[0] - 1]
            imu["gyr"][idx] = imu["gyr"][idx[0] - 1]
    elif f.kind == "bias":
        imu["acc"][w] += np.asarray(f.params.get("acc", [0, 0, 0]), float)
        imu["gyr"][w] += np.asarray(f.params.get("gyr", [0, 0, 0]), float)
    elif f.kind == "stamp_backward":
        idx = np.flatnonzero(w)[:: int(f.params.get("every", 10))]
        imu["stamp"][idx] -= float(f.params.get("delta", 0.003))
    elif f.kind == "stamp_jump":
        imu["stamp"][w] += float(f.params.get("offset", 0.5))
    else:
        raise ValueError(f.kind)
    return imu


def _vo(vo, f, a, b):
    out, last_D = [], None
    for m in vo:
        inw = a <= m["t_rx"] < b
        if not inw:
            last_D = m["D"]
            out.append(m)
            continue
        if f.kind == "dropout":
            continue
        if f.kind == "frozen":
            if last_D is not None:
                m["D"] = last_D.copy()
        elif f.kind == "scale":
            D = m["D"].copy()
            D[:3, 3] *= float(f.params.get("s", 1.5))
            m["D"] = D
        elif f.kind == "stamp_delay":
            d = float(f.params.get("delta", 0.2))
            m["stamp"] -= d
            if m["src_stamp"] is not None:
                m["src_stamp"] -= d
        else:
            raise ValueError(f.kind)
        out.append(m)
    return out


def _abs(abs_, f, a, b):
    out, last_A, k = [], None, 0
    for m in abs_:
        inw = a <= m["t_rx"] < b
        if not inw:
            last_A = m["A"]
            out.append(m)
            continue
        if f.kind == "dropout":
            continue
        A = m["A"].copy()
        if f.kind == "frozen":
            if last_A is not None:
                A = last_A.copy()
        elif f.kind == "outlier":
            A[0, 3] += float(f.params.get("offset", 2.0)) * (1 if k % 2 == 0 else -1)
            k += 1
        elif f.kind == "stale":
            m["stamp"] -= float(f.params.get("delta", 3.0))
        elif f.kind == "offset":
            A[:3, 3] += np.asarray(f.params.get("xyz", [1.0, 0, 0]), float)
        else:
            raise ValueError(f.kind)
        m["A"] = A
        out.append(m)
    return out


# ------------------------------------------------------------------------------------------------ scenarios
T0 = 40.0   # every fault starts 40 s into the run, after the filter has converged

# (name, faults, acceptable worst modes inside the fault window, must return to FULL)
#   "return to FULL" is measured from the end of the fault, or from detection for persistent faults.
D, DR, CS = ("DEGRADED",), ("DEAD_RECKONING",), ("CONTROLLED_STOP",)
SCENARIOS = [
    ("nominal (no fault)", [], ("FULL", "DEGRADED"), False),
    ("VO dropout 5 s", [Fault("vo", "dropout", T0, T0 + 5)], D, True),
    ("VO frozen output 5 s", [Fault("vo", "frozen", T0, T0 + 5)], D, True),
    ("VO scale error x1.5, 10 s", [Fault("vo", "scale", T0, T0 + 10, dict(s=1.5))], D, True),
    ("VO stamps 0.2 s late, 5 s", [Fault("vo", "stamp_delay", T0, T0 + 5, dict(delta=0.2))], D, True),
    ("ABS dropout 20 s", [Fault("abs", "dropout", T0, T0 + 20)], D, True),
    ("ABS outliers +-2 m, 20 s", [Fault("abs", "outlier", T0, T0 + 20, dict(offset=2.0))], D, True),
    ("ABS frozen 20 s", [Fault("abs", "frozen", T0, T0 + 20)], D, True),
    ("ABS stamps 3 s stale, 20 s", [Fault("abs", "stale", T0, T0 + 20, dict(delta=3.0))], D, True),
    ("ABS step to 1 m offset (persistent)", [Fault("abs", "offset", T0, np.inf, dict(xyz=[1.0, 0, 0]))],
     ("DEGRADED", "CONTROLLED_STOP"), False),
    ("VO + ABS dropout 5 s", [Fault("vo", "dropout", T0, T0 + 5), Fault("abs", "dropout", T0, T0 + 5)], DR, True),
    ("VO + ABS dropout 15 s", [Fault("vo", "dropout", T0, T0 + 15), Fault("abs", "dropout", T0, T0 + 15)], CS, True),
    ("IMU dropout 0.5 s", [Fault("imu", "dropout", T0, T0 + 0.5)], CS, True),
    ("IMU frozen output 2 s", [Fault("imu", "frozen", T0, T0 + 2)], CS, True),
    ("IMU gyro bias step 0.05 rad/s (persistent)", [Fault("imu", "bias", T0, np.inf, dict(gyr=[0, 0, 0.05]))], D, True),
    ("IMU accel bias step 0.5 m/s^2 (persistent)", [Fault("imu", "bias", T0, np.inf, dict(acc=[0.5, 0, 0]))], D, True),
    ("IMU stamps: every 10th 8 ms backwards, 10 s", [Fault("imu", "stamp_backward", T0, T0 + 10,
                                                          dict(every=10, delta=0.008))], ("FULL",), True),
    ("IMU clock jump +0.5 s for 1 s", [Fault("imu", "stamp_jump", T0, T0 + 1, dict(offset=0.5))], CS, True),
]
