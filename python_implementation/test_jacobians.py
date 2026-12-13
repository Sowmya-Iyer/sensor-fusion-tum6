"""Check every analytic factor Jacobian in fgo.py against central differences on the manifold.

usage: python -I test_jacobians.py      (exits non-zero on failure)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geometry import so3_exp                                                              # noqa: E402
from fgo import (AbsPoseFactor, BiasFactor, FixedLagSmoother, ImuFactor, Node, Preint,  # noqa: E402
                 RelPoseFactor)


def main():
    rng = np.random.default_rng(0)

    def rnd_node():
        return Node(0, rng.normal(size=3), rng.normal(size=3), so3_exp(rng.normal(size=3)),
                    rng.normal(size=3) * .1, rng.normal(size=3) * .01, 0)

    sm = FixedLagSmoother(rnd_node(), (1, 1, 1, 1, 1))
    a, b = rnd_node(), rnd_node()
    D = np.eye(4)
    D[:3, :3] = so3_exp(rng.normal(size=3))
    D[:3, 3] = rng.normal(size=3)
    pre = Preint(a.ba + rng.normal(size=3) * .01, a.bg + rng.normal(size=3) * .001, 0.01, 0.001)
    for _ in range(40):
        pre.add(rng.normal(size=3) + np.array([0, 0, 9.8]), rng.normal(size=3) * 0.5, 0.005)
    worst = 0.0
    for fac, xs in [(RelPoseFactor(0, 1, D, np.eye(6)), [a, b]), (AbsPoseFactor(0, D, np.eye(6)), [a]),
                    (BiasFactor(0, 1, 0.1, .01, .001), [a, b]), (ImuFactor(0, 1, pre), [a, b])]:
        Ja = fac.jac(xs)
        Jn = sm._numjac(fac, xs, len(fac.residual(xs)), 1e-6)
        err = np.abs(Ja - Jn).max()
        worst = max(worst, err)
        print(f"{type(fac).__name__:14s} max |analytic - numeric| = {err:.2e}")
    sys.exit(0 if worst < 1e-6 else 1)


if __name__ == "__main__":
    main()
