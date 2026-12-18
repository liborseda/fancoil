"""Small numerical helpers shared by the device models."""

from __future__ import annotations

import numpy as np


def reg_nonzero_power(x, n: float, delta: float = 0.05):
    """|x|**n, replaced near zero by an even quartic that keeps value, slope and
    curvature at |x| = delta and stays positive at x = 0.

    Same regularisation as Buildings.Utilities.Math.Functions.regNonZeroPower
    of the Modelica Buildings Library (requires 0 < n < 2). Used for heat
    transfer laws q = c |dT|**(m - 1) dT, whose conductance c |dT|**(m - 1)
    must not vanish (or blow up) at dT = 0.
    """
    x = np.asarray(x, dtype=float)
    ax = np.abs(x)
    d2 = delta * delta
    y_d = delta**n
    yp_d = n * delta ** (n - 1.0)
    ypp_d = n * (n - 1.0) * delta ** (n - 2.0)
    a1 = -(yp_d / delta - ypp_d) / d2 / 8.0
    a3 = (ypp_d - 12.0 * a1 * d2) / 2.0
    a5 = y_d - d2 * (a3 + d2 * a1)
    x2 = x * x
    near = a5 + x2 * (a3 + x2 * a1)
    out = np.where(ax > delta, np.power(np.maximum(ax, delta), n), near)
    return out if out.ndim else float(out)
