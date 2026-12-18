"""Ports of Modelica Buildings Library models, for cross-checking.

`RadiatorEN442_2` re-implements Buildings.Fluid.HeatExchangers.Radiators.
RadiatorEN442_2 (Modelica Buildings Library, BSD licence, see
validation/modelica_buildings/LICENSE.txt): nEle well-mixed water volumes in
series, the dry mass lumped with the water, and the EN 442 power law split
into a convective and a radiative part. The nominal UA is found from the
model's own discretised steady state, as in the original.

`read_reference` reads the Dymola regression results that the library keeps
for its examples (copies in validation/modelica_buildings/).

These ports are references, not part of the parcel models: they use plain
explicit Runge-Kutta integration and are meant for short validation runs.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .core.functions import reg_nonzero_power

# Buildings.Media.Water (Modelica.Media.Water.ConstantPropertyLiquidWater)
CP_WATER = 4184.0
RHO_WATER = 995.586
T_DEFAULT = 20.0


def read_reference(path) -> dict[str, np.ndarray]:
    """Read a Dymola reference-result file: {'time': t, name: values, ...} (SI units)."""
    txt = Path(path).read_text()
    out: dict[str, np.ndarray] = {}
    for m in re.finditer(r"^([^=\n]+)=\[([^\]]*)\]", txt, re.M):
        out[m.group(1).strip()] = np.array([float(v) for v in m.group(2).split(",")])
    n = max(len(v) for k, v in out.items() if k != "time")
    t0, t1 = out["time"][0], out["time"][-1]
    out["time"] = np.linspace(t0, t1, n)
    for k, v in list(out.items()):
        if len(v) == 2 and n > 2:  # constant signals are stored as start/end
            out[k] = np.linspace(v[0], v[1], n)
    return out


def _bisect(f, lo: float, hi: float, tol: float = 1e-12) -> float:
    """Root of an increasing function on [lo, hi]."""
    flo = f(lo)
    if flo > 0:
        return lo
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def power_linearized(x: float, n: float, x0: float) -> float:
    """Buildings.Utilities.Math.Functions.powerLinearized."""
    if x > x0:
        return x**n
    return x0**n * (1.0 - n) + n * x0 ** (n - 1.0) * x


@dataclass
class RadiatorEN442_2:
    """Port of the Modelica Buildings radiator (heating mode, flow from a to b).

    Temperatures in degC. Defaults as in the Modelica model.
    """

    Q_flow_nominal: float
    T_a_nominal: float
    T_b_nominal: float
    TAir_nominal: float = 20.0
    TRad_nominal: float | None = None
    n: float = 1.24
    fraRad: float = 0.35
    nEle: int = 5
    VWat: float | None = None  # m3, default 5.8e-6 * Q_flow_nominal
    mDry: float | None = None  # kg, default 0.0263 * Q_flow_nominal
    cp: float = CP_WATER
    rho: float = RHO_WATER
    delta: float = 0.05

    def __post_init__(self):
        if self.TRad_nominal is None:
            self.TRad_nominal = self.TAir_nominal
        if self.VWat is None:
            self.VWat = 5.8e-6 * abs(self.Q_flow_nominal)
        if self.mDry is None:
            self.mDry = 0.0263 * abs(self.Q_flow_nominal)
        self.m_flow_nominal = abs(self.Q_flow_nominal / self.cp / (self.T_a_nominal - self.T_b_nominal))
        self.mSenFac = 1.0 + 500.0 * self.mDry / (self.VWat * self.cp * self.rho)
        self.C = self.VWat / self.nEle * self.rho * self.cp * self.mSenFac  # J/K per volume
        self.UAEle = self._nominal_ua()
        self.T = np.full(self.nEle, T_DEFAULT)

    def _nominal_ua(self) -> float:
        """Solve the initial equations of the Modelica model for UAEle."""
        x0a = 0.1 * (self.T_b_nominal - self.TAir_nominal)
        x0r = 0.1 * (self.T_b_nominal - self.TRad_nominal)

        def q_of(ua, ti):
            return ua * (self.fraRad * power_linearized(ti - self.TRad_nominal, self.n, x0r)
                         + (1 - self.fraRad) * power_linearized(ti - self.TAir_nominal, self.n, x0a))

        def total(ua):
            t = self.T_a_nominal
            q = 0.0
            for _ in range(self.nEle):
                # T_i = T_{i-1} - Q_i(T_i) / (m cp): monotone in T_i, solve by bisection
                ti = _bisect(lambda x: x - t + q_of(ua, x) / (self.m_flow_nominal * self.cp),
                             min(self.TAir_nominal, self.TRad_nominal) - 50.0, t)
                q += q_of(ua, ti)
                t = ti
            return q

        lo, hi = 1e-6, self.Q_flow_nominal
        for _ in range(200):
            mid = math.sqrt(lo * hi)
            if total(mid) > self.Q_flow_nominal:
                hi = mid
            else:
                lo = mid
        return math.sqrt(lo * hi)

    def heat(self, T, TAir, TRad):
        """Convective and radiative heat from every volume to the room [W]."""
        dc = T - TAir
        dr = T - TRad
        qc = (1 - self.fraRad) * self.UAEle * dc * reg_nonzero_power(dc, self.n - 1, self.delta)
        qr = self.fraRad * self.UAEle * dr * reg_nonzero_power(dr, self.n - 1, self.delta)
        return qc, qr

    def rhs(self, T, m_flow, T_in, TAir, TRad):
        qc, qr = self.heat(T, TAir, TRad)
        upstream = np.concatenate([[T_in], T[:-1]])
        return (m_flow * self.cp * (upstream - T) - qc - qr) / self.C

    def advance(self, dt: float, m_flow: float, T_in: float, TAir: float, TRad: float | None = None, h: float = 1.0):
        """RK4 over dt with internal step <= h; returns mean (Q, Q_conv, Q_rad, T_out) over dt."""
        if TRad is None:
            TRad = TAir
        steps = max(1, int(math.ceil(dt / h)))
        hh = dt / steps
        acc = np.zeros(4)
        for _ in range(steps):
            T = self.T
            k1 = self.rhs(T, m_flow, T_in, TAir, TRad)
            k2 = self.rhs(T + 0.5 * hh * k1, m_flow, T_in, TAir, TRad)
            k3 = self.rhs(T + 0.5 * hh * k2, m_flow, T_in, TAir, TRad)
            k4 = self.rhs(T + hh * k3, m_flow, T_in, TAir, TRad)
            self.T = T + hh / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            qc, qr = self.heat(0.5 * (T + self.T), TAir, TRad)
            acc += np.array([qc.sum() + qr.sum(), qc.sum(), qr.sum(), 0.5 * (T[-1] + self.T[-1])])
        return acc / steps

    def steady(self, m_flow: float, T_in: float, TAir: float, TRad: float | None = None):
        """Steady state by marching volume by volume; returns (Q, T_out)."""
        if TRad is None:
            TRad = TAir
        def q_of(x):
            qc, qr = self.heat(np.array([x]), TAir, TRad)
            return float(qc[0] + qr[0])

        t = T_in
        q = 0.0
        for _ in range(self.nEle):
            ti = _bisect(lambda x: x - t + q_of(x) / (m_flow * self.cp), min(TAir, TRad) - 50.0, t)
            q += q_of(ti)
            t = ti
        return q, t
