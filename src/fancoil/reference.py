"""Eulerian finite-volume reference model (fixed grid, RK4).

Used as an independent "truth" when run with a fine grid, and as the
conventional scheme the parcel model is compared against. With a coarse grid
it shows the numerical diffusion the convection-oriented model avoids.
"""

from __future__ import annotations

import numpy as np

from .engine import StepResult
from .params import CoilParams
from .steady import steady_state


class FVMCoil:
    def __init__(self, params: CoilParams, n_cells: int = 1000, limiter: str | None = "vanleer", cfl: float = 0.5):
        if limiter not in (None, "upwind", "vanleer"):
            raise ValueError("limiter must be None/'upwind' or 'vanleer'")
        self.params = params
        self.N = n_cells
        self.limiter = None if limiter == "upwind" else limiter
        self.cfl = cfl
        self.reset()

    def reset(self, T_water=20.0, T_body=None) -> None:
        self.Tw = np.full(self.N, 0.0) + T_water
        self.Tb = np.full(self.N, 0.0) + (T_water if T_body is None else T_body)
        self.time = 0.0

    def reset_steady(self, m_w: float, V_a: float, T_wi: float, T_ai: float) -> None:
        """Start from the exact steady state of the model PDE (cell averages).

        The grid's own steady state differs slightly (numerical diffusion), so a
        coarse grid drifts a little from here."""
        s = steady_state(self.params, max(float(m_w), 0.0), V_a, T_wi, T_ai)
        tw, tb = s.cell_averages(np.linspace(0.0, 1.0, self.N + 1))
        self.reset(tw, tb)

    @property
    def T_water(self) -> np.ndarray:
        return self.Tw.copy()

    @property
    def T_body(self) -> np.ndarray:
        return self.Tb.copy()

    @property
    def T_outlet(self) -> float:
        return float(self.Tw[-1])

    def stored_energy(self) -> float:
        p = self.params
        return p.C_water / self.N * self.Tw.sum() + p.C_body / self.N * self.Tb.sum()

    def heat_rate(self, V_a: float, T_ai: float) -> float:
        return float(self.params.UA_ba(V_a) / self.N * (self.Tb - T_ai).sum())

    def _faces(self, tw, t_wi):
        faces = np.empty(self.N + 1)
        faces[0] = t_wi
        if self.limiter is None:
            faces[1:] = tw
            return faces
        tm = np.concatenate(([t_wi], tw[:-1]))
        tp = np.concatenate((tw[1:], tw[-1:]))
        den = tp - tw
        num = tw - tm
        safe = np.where(np.abs(den) > 1e-14, den, 1.0)
        r = np.where(np.abs(den) > 1e-14, num / safe, 0.0)
        phi = (r + np.abs(r)) / (1.0 + np.abs(r))
        faces[1:] = tw + 0.5 * phi * den
        return faces

    def advance(self, dt: float, m_w: float, V_a: float, T_wi: float, T_ai: float) -> StepResult:
        p = self.params
        m_w = max(float(m_w), 0.0)
        ua_wb, ua_ba = p.UA_wb(m_w), p.UA_ba(V_a)
        n = self.N
        m_c = p.m_water / n
        b_l = ua_wb / p.C_water
        b_b = ua_wb / p.C_body
        b_a = ua_ba / p.C_body
        a_c = ua_ba / n
        adv = m_w / m_c

        def rhs(tw, tb):
            f = self._faces(tw, T_wi)
            dtw = adv * (f[:-1] - f[1:]) + b_l * (tb - tw)
            dtb = b_b * (tw - tb) + b_a * (T_ai - tb)
            q = a_c * (tb - T_ai).sum()
            return dtw, dtb, q, f[-1]

        h_max = np.inf
        if adv > 0:
            h_max = self.cfl / adv
        h_max = min(h_max, 0.5 / max(b_l, b_b + b_a, 1e-12))
        n_sub = max(1, int(np.ceil(dt / h_max - 1e-9)))
        h = dt / n_sub
        tw, tb = self.Tw, self.Tb
        energy = 0.0
        out_heat = 0.0
        for _ in range(n_sub):
            k1w, k1b, q1, o1 = rhs(tw, tb)
            k2w, k2b, q2, o2 = rhs(tw + 0.5 * h * k1w, tb + 0.5 * h * k1b)
            k3w, k3b, q3, o3 = rhs(tw + 0.5 * h * k2w, tb + 0.5 * h * k2b)
            k4w, k4b, q4, o4 = rhs(tw + h * k3w, tb + h * k3b)
            tw = tw + h / 6.0 * (k1w + 2 * k2w + 2 * k3w + k4w)
            tb = tb + h / 6.0 * (k1b + 2 * k2b + 2 * k3b + k4b)
            energy += h / 6.0 * (q1 + 2 * q2 + 2 * q3 + q4)
            out_heat += h / 6.0 * (o1 + 2 * o2 + 2 * o3 + o4)
        self.Tw, self.Tb = tw, tb
        self.time += dt
        q = energy / dt
        t_wo = out_heat / dt if m_w > 0 else tw[-1]
        t_ao = p.air_outlet_temperature(q, V_a, T_ai)
        return StepResult(q, t_wo, t_ao, [])
