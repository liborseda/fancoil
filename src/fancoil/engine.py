"""Convection-oriented ("moving parcels") coil model.

This is a Python implementation of the mixed-mesh finite volume method of
Dostal & Havlena (ICCA 2016; Mathematics 9(20) 2609, 2021): the water is a
train of N well-mixed parcels that moves through a fixed mesh of M body
(tube + fin) cells. Transport is exact: nothing is smeared by numerical
diffusion, and temperature fronts travel at the water velocity.

Geometry, in "slot" units along the tube (slot k spans [k, k+1], k = 0..N-1):

* parcel i (i = 0..N) spans [i - 1 + p, i + p], where p in [0, 1) is the
  phase of the parcel train. Parcel 0 is entering the coil, parcel N leaving.
* when p reaches 1 the train is re-indexed: parcel N has left the coil (it is
  the outlet water), every parcel moves up one index and a new parcel with
  the current inlet temperature becomes parcel 0.
* body cell j covers slots [j*n, (j+1)*n) with n = parcels_per_cell.

Between two re-indexings the system is linear with a matrix that depends
linearly on p, dz/dt = (A1 + p(t) A2) z. Each segment is integrated with a
Magnus exponential (order 1 is the scheme of the 2021 paper, order 2 adds the
commutator term). Unlike the original code, the phase is a state, so a step
may end anywhere between two re-indexings and zero water flow needs no
special treatment: the parcels simply stop.

Optionally ("steady-state correction", the trick of the 2021 paper) an affine
term is added to every segment so that the discrete model reproduces the
exact steady state of the PDE even with very few parcels. The term is energy
neutral.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ._expm import expm
from .params import CoilParams
from .steady import series_ua


@dataclass
class StepResult:
    Q: float  # mean heat rate to the air over the step [W]
    T_wo: float  # mean temperature of the parcel at the outlet during the step [degC]
    #              (simulate() replaces it by the energy-consistent value from the exits)
    T_ao: float  # mean air outlet temperature [degC]
    exits: list = field(default_factory=list)  # (time, temperature) of parcels that left


def _int_exp(k: float, n: int, s0: np.ndarray, s1: np.ndarray) -> np.ndarray:
    """Integral of exp(k s / n) ds from s0 to s1 (s in slot units)."""
    if abs(k) < 1e-12:
        return s1 - s0
    return (np.exp(k * s1 / n) - np.exp(k * s0 / n)) * n / k


class ParcelCoil:
    """Dry water-to-air coil with Lagrangian water parcels over a fixed body mesh."""

    def __init__(
        self,
        params: CoilParams,
        n_parcels: int = 20,
        parcels_per_cell: int = 1,
        magnus_order: int = 2,
        ss_correction: bool = True,
    ):
        if n_parcels < 1 or parcels_per_cell < 1 or n_parcels % parcels_per_cell:
            raise ValueError("n_parcels must be a positive multiple of parcels_per_cell")
        if magnus_order not in (1, 2):
            raise ValueError("magnus_order must be 1 or 2")
        self.params = params
        self.N = n_parcels
        self.nwb = parcels_per_cell
        self.M = n_parcels // parcels_per_cell
        self.magnus_order = magnus_order
        self.ss_correction = ss_correction

        N, M = self.N, self.M
        # state vector layout: [Tw_0..Tw_N, Tb_0..Tb_{M-1}, Ta, E]
        self.iw = slice(0, N + 1)
        self.ib = slice(N + 1, N + 1 + M)
        self.ia = N + 1 + M
        self.ie = N + 2 + M
        self.n = N + 3 + M

        o1 = np.zeros((N + 1, M))  # overlap parcel/body cell at p = 0
        o2 = np.zeros((N + 1, M))  # d(overlap)/dp
        for i in range(1, N + 1):
            o1[i, (i - 1) // self.nwb] += 1.0
            o2[i, (i - 1) // self.nwb] -= 1.0
        for i in range(0, N):
            o2[i, i // self.nwb] += 1.0
        self._o1, self._o2 = o1, o2
        self._cache: dict = {}
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self, T_water=20.0, T_body=None) -> None:
        """Set initial temperatures. T_water: scalar or N+1 values (parcel 0 = entering)."""
        z = np.zeros(self.n)
        z[self.iw] = T_water
        z[self.ib] = T_water if T_body is None else T_body
        if T_body is None and np.ndim(T_water):
            z[self.ib] = np.asarray(T_water, float)[1 :: self.nwb][: self.M]
        self.z = z
        self.phase = 0.0
        self.time = 0.0
        self._inlet_set = False  # parcel 0 takes the inlet temperature at the first step
        self.energy_in = 0.0  # water energy brought in by parcels [J] (relative to 0 degC)
        self.energy_out = 0.0  # water energy carried out by parcels [J]
        self.energy_to_air = 0.0  # heat delivered to the air [J]

    @property
    def parcel_mass(self) -> float:
        return self.params.m_water / self.N

    @property
    def T_water(self) -> np.ndarray:
        return self.z[self.iw].copy()

    @property
    def T_body(self) -> np.ndarray:
        return self.z[self.ib].copy()

    def parcel_positions(self) -> np.ndarray:
        """Normalised position (0 = inlet, 1 = outlet) of every parcel centre."""
        return (np.arange(self.N + 1) - 0.5 + self.phase) / self.N

    def inside_fraction(self) -> np.ndarray:
        """Fraction of each parcel that is inside the coil."""
        f = np.ones(self.N + 1)
        f[0] = self.phase
        f[-1] = 1.0 - self.phase
        return f

    def stored_energy(self) -> float:
        """Energy of all N+1 parcels and the body relative to 0 degC [J]."""
        cw = self.params.C_water / self.N
        return cw * self.z[self.iw].sum() + self.params.C_body / self.M * self.z[self.ib].sum()

    def heat_rate(self, V_a: float, T_ai: float) -> float:
        ua_cell = self.params.UA_ba(V_a) / self.M
        return float(ua_cell * (self.z[self.ib] - T_ai).sum())

    # --------------------------------------------------------------- matrices
    def _matrices(self, ua_wb: float, ua_ba: float):
        p, N, M = self.params, self.N, self.M
        b_l = ua_wb / p.C_water  # per parcel: (UA_wb/N) / (C_w/N)
        b_b = ua_wb / p.C_body * M / N  # per body cell: (UA_wb/N) / (C_b/M)
        b_a = ua_ba / p.C_body  # per body cell: (UA_ba/M) / (C_b/M)

        def build(o, constant_part):
            a = np.zeros((self.n, self.n))
            a[self.iw, self.ib] = b_l * o
            a[self.iw, self.iw] -= np.diag(b_l * o.sum(axis=1))
            a[self.ib, self.iw] = b_b * o.T
            if constant_part:
                a[self.ib, self.ib] -= (b_b * self.nwb + b_a) * np.eye(M)
                a[self.ib, self.ia] = b_a
                a[self.ie, self.ib] = ua_ba / M
                a[self.ie, self.ia] = -ua_ba
            return a

        return build(self._o1, True), build(self._o2, False)

    def _ss_vectors(self, phase: float, k: float, r: float, q_coef: float, elapsed: float):
        """Exact steady state at a given phase as  X = cw * T_wi + ca * T_ai."""
        N = self.N
        f = np.zeros(self.n)
        i = np.arange(N + 1, dtype=float)
        s0, s1 = i - 1.0 + phase, i + phase
        a0, a1 = np.clip(s0, 0, N), np.clip(s1, 0, N)
        before = np.clip(-s0, 0.0, 1.0)  # still upstream of the inlet (parcel 0)
        after = np.clip(s1 - N, 0.0, 1.0)  # already downstream of the outlet (parcel N)
        f[self.iw] = _int_exp(k, N, a0, a1) + before + after * np.exp(k)
        j = np.arange(self.M, dtype=float) * self.nwb
        f[self.ib] = r * _int_exp(k, N, j, j + self.nwb) / self.nwb
        cw = f.copy()
        ca = 1.0 - f
        cw[self.ia], ca[self.ia] = 0.0, 1.0
        cw[self.ie], ca[self.ie] = q_coef * elapsed, -q_coef * elapsed
        return cw, ca

    def _propagator(self, dt, p0, p1, m_w, ua_wb, ua_ba):
        full = p0 == 0.0 and p1 == 1.0
        key = (dt, m_w, ua_wb, ua_ba) if full else None
        if key is not None and key in self._cache:
            return self._cache[key]
        a1, a2 = self._matrices(ua_wb, ua_ba)
        omega = dt * (a1 + 0.5 * (p0 + p1) * a2)
        if self.magnus_order == 2 and p1 != p0:
            omega -= dt * dt / 12.0 * (p1 - p0) * (a1 @ a2 - a2 @ a1)
        phi = expm(omega)
        dw = da = None
        if self.ss_correction and m_w > 0:
            cp = self.params.cp_water
            ua = series_ua(ua_wb, ua_ba)
            k = -ua / (m_w * cp)
            total = ua_wb + ua_ba
            r = ua_wb / total if total > 0 else 1.0
            q_coef = m_w * cp * (1.0 - np.exp(k))
            cw0, ca0 = self._ss_vectors(p0, k, r, q_coef, 0.0)
            cw1, ca1 = self._ss_vectors(p1, k, r, q_coef, dt)
            dw, da = cw1 - phi @ cw0, ca1 - phi @ ca0
        out = (phi, dw, da)
        if key is not None:
            if len(self._cache) > 512:
                self._cache.clear()
            self._cache[key] = out
        return out

    # ------------------------------------------------------------- stepping
    def advance(self, dt: float, m_w: float, V_a: float, T_wi: float, T_ai: float) -> StepResult:
        """Advance by dt seconds with inputs held constant over the step."""
        if dt <= 0:
            raise ValueError("dt must be positive")
        p = self.params
        m_w = max(float(m_w), 0.0)
        ua_wb, ua_ba = p.UA_wb(m_w), p.UA_ba(V_a)
        m_e = p.m_water / self.N
        N = self.N
        c_parcel = p.C_water / N
        # The part of parcel 0 that has not entered yet is inlet water: it follows the
        # current inlet temperature. This keeps the inflowing energy equal to the
        # mass-weighted inlet temperature over the parcel's entry.
        if not self._inlet_set:
            self.energy_in += c_parcel * (T_wi - self.z[0])  # replace the reset value
            self.z[0] = T_wi
            self._inlet_set = True
            self._t_inlet = T_wi
        elif T_wi != self._t_inlet:
            delta = (1.0 - self.phase) * (T_wi - self._t_inlet)
            self.z[0] += delta
            self.energy_in += c_parcel * delta
            self._t_inlet = T_wi
        remaining = dt
        energy = 0.0
        out_mass = out_heat = 0.0
        exits = []
        t_local = 0.0
        while remaining > 1e-12 * dt:
            if m_w > 0:
                t_shift = (1.0 - self.phase) * m_e / m_w
                if t_shift <= remaining * (1.0 + 1e-12):
                    seg, p1 = t_shift, 1.0
                else:
                    seg = remaining
                    p1 = min(self.phase + seg * m_w / m_e, 1.0)
            else:
                seg, p1 = remaining, self.phase
            phi, dw, da = self._propagator(seg, self.phase, p1, m_w, ua_wb, ua_ba)
            z = self.z
            z[self.ia], z[self.ie] = T_ai, 0.0
            t_out0 = z[N]
            z = phi @ z
            if dw is not None:
                z += dw * T_wi + da * T_ai
            energy += z[self.ie]
            out_mass += m_w * seg
            out_heat += m_w * seg * 0.5 * (t_out0 + z[N])
            t_local += seg
            if p1 >= 1.0:
                exits.append((self.time + t_local, z[N]))
                self.energy_out += c_parcel * z[N]
                z[1 : N + 1] = z[0:N].copy()
                z[0] = T_wi
                self.energy_in += c_parcel * T_wi
                self.phase = 0.0
            else:
                self.phase = p1
            self.z = z
            remaining -= seg
        self.time += dt
        self.energy_to_air += energy
        q = energy / dt
        t_wo = out_heat / out_mass if out_mass > 0 else self.z[N]
        t_ao = T_ai + q / (p.cv_air * V_a) if V_a > 0 else np.nan
        return StepResult(q, t_wo, t_ao, exits)
