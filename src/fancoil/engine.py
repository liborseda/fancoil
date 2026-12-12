"""Convection-oriented ("moving parcels") coil model.

This is a Python implementation of the mixed-mesh finite volume method of
Dostal & Havlena (ICCA 2016; Mathematics 9(20) 2609, 2021): the water is a
train of N well-mixed parcels that moves through a fixed mesh of M body
(tube + fin) cells. Transport is exact: nothing is smeared by numerical
diffusion, and temperature fronts travel at the water velocity.

Geometry, in "slot" units along the tube (slot k spans [k, k+1], k = 0..N-1):

* parcel i (i = 0..N) spans [i - 1 + p, i + p], where p in [0, 1) is the
  phase of the parcel train. Parcel 0 is entering the coil, parcel N leaving.
* only water inside the coil is part of the model. The entering parcel holds
  the fraction p that has entered (it fills with water at the current inlet
  temperature); the exiting parcel holds the fraction 1 - p still inside (it
  drains at its own temperature, which is the outlet temperature).
* when p reaches 1 the train is re-indexed: parcel N has left, every parcel
  moves up one index and an empty parcel 0 starts to fill.
* body cell j covers slots [j*n, (j+1)*n) with n = parcels_per_cell.

The entering parcel is carried as H = p * T (energy per parcel heat
capacity). With that choice the system between two re-indexings is linear
with a matrix that depends linearly on p, dz/dt = (A1 + p(t) A2) z, and each
segment is integrated with a Magnus exponential (order 1 is the scheme of the
2021 paper, order 2 adds the commutator term). The phase is a state, so a step
may end anywhere between two re-indexings and zero water flow needs no special
treatment: the parcels simply stop.

Optionally ("steady-state correction", the trick of the 2021 paper) an affine
term is added to every segment so that the discrete model reproduces the
exact steady state of the PDE, including the outlet temperature, even with
very few parcels.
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
    T_wo: float  # mean water outlet temperature over the step [degC] (the outlet-end water if no flow)
    T_ao: float  # mean air outlet temperature [degC]
    exits: list = field(default_factory=list)  # (time, temperature) of parcels that finished leaving


def _int_exp(k: float, n: int, s0, s1):
    """Integral of exp(k s / n) ds from s0 to s1 (s in slot units)."""
    s0 = np.asarray(s0, dtype=float)
    s1 = np.asarray(s1, dtype=float)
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
        # state vector: [H, T_1..T_{N-1}, T_N, Tb_0..Tb_{M-1}, Ta, Twi, E, F]
        #   H  = p * T_0, entering parcel
        #   Ta, Twi: inputs held constant over a segment
        #   E  = heat to the air during the segment [J]
        #   F  = time integral of the outlet temperature during the segment [K s]
        self.ib = slice(N + 1, N + 1 + M)
        self.ib0, self.ibl = N + 1, N + M
        self.ia = N + M + 1
        self.iwi = N + M + 2
        self.ie = N + M + 3
        self.iF = N + M + 4
        self.n = N + M + 5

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
        """Set initial temperatures: scalars, or N+1 water values (index 0, the empty
        entering parcel, is ignored) and M body values."""
        z = np.zeros(self.n)
        tw = np.broadcast_to(np.asarray(T_water, dtype=float), (self.N + 1,))
        z[1 : self.N + 1] = tw[1:]
        if T_body is None:
            z[self.ib] = tw[1 :: self.nwb][: self.M]
        else:
            z[self.ib] = T_body
        z[self.iwi] = tw[-1]
        self.z = z
        self.phase = 0.0
        self.time = 0.0
        self.energy_in = 0.0  # water energy brought in [J] (relative to 0 degC)
        self.energy_out = 0.0  # water energy carried out [J]
        self.energy_to_air = 0.0  # heat delivered to the air [J]

    def reset_steady(self, m_w: float, V_a: float, T_wi: float, T_ai: float) -> None:
        """Start from the exact steady state for constant inputs (at phase 0).

        With the steady-state correction this is a fixed point of the model;
        without it the model settles to its own, slightly different, steady state.
        With no water flow the steady state is the whole coil at the air temperature.
        """
        self.reset(T_ai)
        p = self.params
        m_w = max(float(m_w), 0.0)
        if m_w > 0:
            k, r, q_coef = self._ss_coefficients(m_w, p.UA_wb(m_w), p.UA_ba(V_a))
            cw, ca = self._ss_vectors(0.0, k, r, q_coef, 0.0)
            self.z = cw * float(T_wi) + ca * float(T_ai)
        self.z[self.iwi] = float(T_wi)
        self.z[self.ia] = float(T_ai)

    @property
    def parcel_mass(self) -> float:
        return self.params.m_water / self.N

    @property
    def T_water(self) -> np.ndarray:
        """Temperature of the water in every parcel (entering parcel: the part that has
        entered; while it is empty, the last inlet temperature)."""
        t = self.z[: self.N + 1].copy()
        t[0] = self.z[0] / self.phase if self.phase > 1e-9 else self.z[self.iwi]
        return t

    @property
    def T_body(self) -> np.ndarray:
        return self.z[self.ib].copy()

    @property
    def T_outlet(self) -> float:
        """Temperature of the water at the outlet end of the coil."""
        return float(self.z[self.N])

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
        """Energy of the water inside the coil and of the body, relative to 0 degC [J]."""
        z, N = self.z, self.N
        water = z[0] + z[1:N].sum() + (1.0 - self.phase) * z[N]
        return self.params.C_water / N * water + self.params.C_body / self.M * z[self.ib].sum()

    def heat_rate(self, V_a: float, T_ai: float) -> float:
        ua_cell = self.params.UA_ba(V_a) / self.M
        return float(ua_cell * (self.z[self.ib] - T_ai).sum())

    # --------------------------------------------------------------- matrices
    def _matrices(self, m_w: float, ua_wb: float, ua_ba: float):
        p, N, M = self.params, self.N, self.M
        b_l = ua_wb / p.C_water  # parcel rate: (UA_wb/N) / (C_w/N)
        g_b = ua_wb / p.C_body * M / N  # body rate per unit overlap: (UA_wb/N) / (C_b/M)
        b_a = ua_ba / p.C_body  # body-to-air rate: (UA_ba/M) / (C_b/M)
        p_dot = m_w / self.parcel_mass
        o1, o2 = self._o1, self._o2
        a1 = np.zeros((self.n, self.n))
        a2 = np.zeros((self.n, self.n))
        # entering parcel, H = p T0:  dH/dt = p_dot Twi + b_l (p Tb_0 - H)
        a1[0, 0] = -b_l
        a1[0, self.iwi] = p_dot
        a2[0, self.ib0] = b_l
        # parcels fully inside the coil
        if N > 1:
            a1[1:N, self.ib] = b_l * o1[1:N]
            a2[1:N, self.ib] = b_l * o2[1:N]
            a1[1:N, 1:N] -= b_l * np.eye(N - 1)
        # exiting parcel (inside part only; outflow does not change its temperature)
        a1[N, self.ibl] = b_l
        a1[N, N] = -b_l
        # body cells
        a1[self.ib, 1 : N + 1] = g_b * o1[1:].T
        a2[self.ib, 1 : N + 1] = g_b * o2[1:].T
        a1[self.ib0, 0] += g_b  # g_b * p * T0 = g_b * H
        a1[self.ib, self.ib] -= (g_b * self.nwb + b_a) * np.eye(M)
        a1[self.ib, self.ia] = b_a
        # integrals
        a1[self.ie, self.ib] = ua_ba / M
        a1[self.ie, self.ia] = -ua_ba
        a1[self.iF, N] = 1.0
        return a1, a2

    def _ss_vectors(self, phase: float, k: float, r: float, q_coef: float, elapsed: float):
        """Exact steady state at a given phase as  X = cw * T_wi + ca * T_ai."""
        N = self.N
        cw = np.zeros(self.n)
        ca = np.zeros(self.n)
        h = float(_int_exp(k, N, 0.0, phase))
        cw[0], ca[0] = h, phase - h
        if N > 1:
            i = np.arange(1, N, dtype=float)
            f = _int_exp(k, N, i - 1.0 + phase, i + phase)
            cw[1:N], ca[1:N] = f, 1.0 - f
        inside = 1.0 - phase
        f_n = float(_int_exp(k, N, N - 1.0 + phase, N)) / inside if inside > 1e-12 else np.exp(k)
        cw[N], ca[N] = f_n, 1.0 - f_n
        j = np.arange(self.M, dtype=float) * self.nwb
        f_b = r * _int_exp(k, N, j, j + self.nwb) / self.nwb
        cw[self.ib], ca[self.ib] = f_b, 1.0 - f_b
        cw[self.ia], ca[self.ia] = 0.0, 1.0
        cw[self.iwi], ca[self.iwi] = 1.0, 0.0
        cw[self.ie], ca[self.ie] = q_coef * elapsed, -q_coef * elapsed
        cw[self.iF], ca[self.iF] = np.exp(k) * elapsed, (1.0 - np.exp(k)) * elapsed
        return cw, ca

    def _ss_coefficients(self, m_w, ua_wb, ua_ba):
        cp = self.params.cp_water
        k = -series_ua(ua_wb, ua_ba) / (m_w * cp)
        total = ua_wb + ua_ba
        r = ua_wb / total if total > 0 else 1.0
        q_coef = m_w * cp * (1.0 - np.exp(k))
        return k, r, q_coef

    def _propagator(self, dt, p0, p1, m_w, ua_wb, ua_ba):
        full = p0 == 0.0 and p1 == 1.0
        key = (dt, m_w, ua_wb, ua_ba) if full else None
        if key is not None and key in self._cache:
            return self._cache[key]
        a1, a2 = self._matrices(m_w, ua_wb, ua_ba)
        omega = dt * (a1 + 0.5 * (p0 + p1) * a2)
        if self.magnus_order == 2 and p1 != p0:
            omega -= dt * dt / 12.0 * (p1 - p0) * (a1 @ a2 - a2 @ a1)
        phi = expm(omega)
        dw = da = None
        if self.ss_correction and m_w > 0:
            k, r, q_coef = self._ss_coefficients(m_w, ua_wb, ua_ba)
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
        m_e = self.parcel_mass
        N = self.N
        remaining = dt
        energy = 0.0
        outlet_integral = 0.0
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
            z[self.ia], z[self.iwi], z[self.ie], z[self.iF] = T_ai, T_wi, 0.0, 0.0
            z = phi @ z
            if dw is not None:
                z += dw * T_wi + da * T_ai
            energy += z[self.ie]
            outlet_integral += z[self.iF]
            self.energy_in += m_w * seg * p.cp_water * T_wi
            self.energy_out += m_w * p.cp_water * z[self.iF]
            t_local += seg
            if p1 >= 1.0:
                exits.append((self.time + t_local, z[N]))
                z[2 : N + 1] = z[1:N].copy()
                z[1] = z[0]  # the full entering parcel: H = 1 * T
                z[0] = 0.0
                self.phase = 0.0
            else:
                self.phase = p1
            self.z = z
            remaining -= seg
        self.time += dt
        self.energy_to_air += energy
        q = energy / dt
        t_wo = outlet_integral / dt if m_w > 0 else self.z[N]
        t_ao = p.air_outlet_temperature(q, V_a, T_ai)
        return StepResult(q, t_wo, t_ao, exits)
