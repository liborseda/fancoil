"""Exact steady state of the continuous parcel-exchanger model.

The water flows through M cells of equal length. In cell j the body is a small
thermal network of K nodes; node 0 exchanges heat with the water, every node
may exchange heat with S sinks at fixed temperatures. Conductances are
constant within a cell but may differ from cell to cell.

In steady state the body network at a position x is in equilibrium with the
local water temperature, so its node temperatures are affine in it:

    T_body(x) = a_j T_w(x) + B_j T_sinks,

and the water temperature obeys a linear ODE along the flow,

    dT_w/ds = -c_j T_w + rho_j . u,      u = [T_in, T_sink_1, ..., T_sink_S],

whose solution is exponential within each cell. Everything here is expressed
as coefficient vectors over the inputs u, so that the result is exact for any
inputs and can be used as the affine "steady-state correction" of the
discrete model (Dostal & Havlena 2021, generalised to several sinks, several
body nodes and conductances that vary along the exchanger).

Positions s are in "slot" units: the exchanger is N slots long (one slot per
parcel) and a cell is `nwb` slots long.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _e1(c, d):
    """(1 - exp(-c d)) / c, and its limit d for c -> 0."""
    c = np.asarray(c, dtype=float)
    d = np.asarray(d, dtype=float)
    x = c * d
    small = np.abs(x) < 1e-4
    safe_c = np.where(small, 1.0, c)
    direct = -np.expm1(-x) / safe_c
    series = d * (1.0 - x / 2.0 + x * x / 6.0)
    return np.where(small, series, direct)


def _e2(c, d):
    """(d - (1 - exp(-c d)) / c) / c, and its limit d**2/2 for c -> 0."""
    c = np.asarray(c, dtype=float)
    d = np.asarray(d, dtype=float)
    x = c * d
    small = np.abs(x) < 1e-3
    safe_c = np.where(small, 1.0, c)
    direct = (d - (-np.expm1(-x) / safe_c)) / safe_c
    series = d * d * (0.5 - x / 6.0 + x * x / 24.0 - x**3 / 120.0)
    return np.where(small, series, direct)


def body_response(ua_wb: float, laplacian: np.ndarray, g: np.ndarray, coupled: bool = True):
    """Steady body temperatures of every cell as  a T_w + B T_sinks.

    ua_wb     : water-to-body conductance of the whole exchanger [W/K]
    laplacian : K x K conductance Laplacian of one body network, totals over
                the whole exchanger [W/K]
    g         : (M, K, S) conductances to the sinks, per cell [W/K]
    coupled   : False for no water flow, when the water simply takes the
                temperature of node 0 and exchanges no heat with it.

    Returns a (M, K) and B (M, K, S).
    """
    M, K, S = g.shape
    A = np.broadcast_to(laplacian / M, (M, K, K)).copy()
    idx = np.arange(K)
    A[:, idx, idx] += g.sum(axis=2)
    rhs = np.zeros((M, K, 1 + S))
    rhs[:, :, 1:] = g
    if coupled:
        A[:, 0, 0] += ua_wb / M
        rhs[:, 0, 0] = ua_wb / M
    try:
        if K == 1:  # plain division: exact when the body simply follows one temperature
            den = A[:, 0, 0]
            if np.any(den <= 0.0):
                raise np.linalg.LinAlgError
            sol = rhs / den[:, None, None]
        else:
            sol = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        # a node with no path to the water or to a sink (e.g. no heat transfer at
        # all): its steady temperature is arbitrary; take the water temperature,
        # by coupling every node very weakly to the water.
        eps = 1e-12 * max(1.0, float(np.abs(A).max()))
        A[:, idx, idx] += eps
        rhs[:, :, 0] += eps
        sol = np.linalg.solve(A, rhs)
    return sol[:, :, 0], sol[:, :, 1:]


@dataclass
class SteadyProfile:
    """Steady state of one exchanger, as coefficient vectors over u = [T_in, T_sinks...]."""

    N: int
    nwb: int
    c: np.ndarray  # (M,) decay rate of the water temperature per slot
    rho: np.ndarray  # (M, 1+S) source term per slot
    T0: np.ndarray  # (M, 1+S) water temperature at the start of each cell
    cumI: np.ndarray  # (M+1, 1+S) integral of the water temperature up to each cell boundary
    a: np.ndarray  # (M, K)
    B: np.ndarray  # (M, K, 1+S) body = a * cell-average water + B . u
    g: np.ndarray  # (M, K, S)
    flowing: bool
    _body: np.ndarray | None = None
    _sink: np.ndarray | None = None
    _outlet: np.ndarray | None = None

    @property
    def M(self) -> int:
        return len(self.c)

    def _cell(self, s):
        s = np.asarray(s, dtype=float)
        j = np.clip(np.floor(s / self.nwb).astype(int), 0, self.M - 1)
        return j, s - j * self.nwb

    def water(self, s) -> np.ndarray:
        """Water temperature coefficients at positions s (slot units), shape (..., 1+S)."""
        j, d = self._cell(s)
        if not self.flowing:
            return self.T0[j]
        c = self.c[j][..., None]
        dd = np.asarray(d, dtype=float)[..., None]
        return self.T0[j] * np.exp(-c * dd) + self.rho[j] * _e1(c, dd)

    def integral(self, s) -> np.ndarray:
        """Integral of the water temperature from 0 to s (slot units), shape (..., 1+S)."""
        j, d = self._cell(s)
        dd = np.asarray(d, dtype=float)[..., None]
        if not self.flowing:
            return self.cumI[j] + self.T0[j] * dd
        c = self.c[j][..., None]
        return self.cumI[j] + self.T0[j] * _e1(c, dd) + self.rho[j] * _e2(c, dd)

    def cell_water(self) -> np.ndarray:
        """Cell-average water temperature coefficients, (M, 1+S)."""
        return (self.cumI[1:] - self.cumI[:-1]) / self.nwb

    def body(self) -> np.ndarray:
        """Body node temperature coefficients, (M, K, 1+S)."""
        if self._body is None:
            self._body = self.a[:, :, None] * self.cell_water()[:, None, :] + self.B
        return self._body

    def sink_heat(self) -> np.ndarray:
        """Heat rate to every sink, coefficients (S, 1+S)."""
        if self._sink is None:
            body = self.body()  # (M, K, 1+S)
            out = np.einsum("jks,jkv->sv", self.g, body)
            idx = np.arange(self.g.shape[2])
            out[idx, 1 + idx] -= self.g.sum(axis=(0, 1))
            self._sink = out
        return self._sink

    def outlet(self) -> np.ndarray:
        if self._outlet is None:
            self._outlet = self.water(float(self.N))
        return self._outlet

    def parcels(self, phase: float) -> np.ndarray:
        """Coefficients of the N+1 parcel states at a phase: the entering parcel as
        H = p T (its integral), the others as averages over their part inside."""
        N = self.N
        F = self.integral(np.arange(N + 1, dtype=float) + phase)  # F(k + p), k = 0..N
        out = np.empty((N + 1, F.shape[1]))
        out[0] = F[0]
        out[1:N] = F[1:N] - F[: N - 1]
        inside = 1.0 - phase
        if inside > 1e-12:
            out[N] = (self.cumI[-1] - F[N - 1]) / inside
        else:
            out[N] = self.outlet()
        return out

    # ------------------------------------------------------------ evaluated
    def evaluate(self, T_in: float, T_sinks) -> "SteadyValues":
        u = np.concatenate([[float(T_in)], np.atleast_1d(np.asarray(T_sinks, dtype=float))])
        return SteadyValues(self, u)


@dataclass
class SteadyValues:
    """A steady profile evaluated for given inputs."""

    profile: SteadyProfile
    u: np.ndarray

    @property
    def T_out(self) -> float:
        return float(self.profile.outlet() @ self.u)

    @property
    def Q_sinks(self) -> np.ndarray:
        return self.profile.sink_heat() @ self.u

    @property
    def Q(self) -> float:
        return float(self.Q_sinks.sum())

    @property
    def T_body(self) -> np.ndarray:
        return self.profile.body() @ self.u

    @property
    def T_water_cells(self) -> np.ndarray:
        return self.profile.cell_water() @ self.u

    def water(self, x) -> np.ndarray:
        """Water temperature at normalised positions x in [0, 1]."""
        return self.profile.water(np.asarray(x, dtype=float) * self.profile.N) @ self.u


def steady_profile(
    N: int,
    nwb: int,
    m_cp: float,
    ua_wb: float,
    laplacian: np.ndarray,
    g: np.ndarray,
) -> SteadyProfile:
    """Steady state of the continuous model for capacity rate m_cp [W/K] (0 = no flow)."""
    g = np.asarray(g, dtype=float)
    M, K, S = g.shape
    flowing = m_cp > 0.0
    a, B = body_response(ua_wb, laplacian, g, coupled=flowing and ua_wb > 0.0)
    Bfull = np.concatenate([np.zeros((M, K, 1)), B], axis=2)
    c = np.zeros(M)
    rho = np.zeros((M, 1 + S))
    T0 = np.zeros((M, 1 + S))
    cumI = np.zeros((M + 1, 1 + S))
    if flowing:
        rate = ua_wb / M / (nwb * m_cp)  # per slot, per unit of (T_w - T_body0)
        c = rate * (1.0 - a[:, 0])
        rho = rate * Bfull[:, 0, :]
        e1 = _e1(c, float(nwb))
        e2 = _e2(c, float(nwb))
        dec = np.exp(-c * nwb)
        t = np.zeros(1 + S)
        t[0] = 1.0
        for j in range(M):
            T0[j] = t
            t = t * dec[j] + rho[j] * e1[j]
        cumI[1:] = np.cumsum(T0 * e1[:, None] + rho * e2[:, None], axis=0)
    else:
        # no flow: the water stands at the temperature of node 0 of its cell
        T0 = Bfull[:, 0, :].copy()
        a = np.zeros_like(a)
        cumI[1:] = np.cumsum(T0 * nwb, axis=0)
    return SteadyProfile(N=N, nwb=nwb, c=c, rho=rho, T0=T0, cumI=cumI, a=a, B=Bfull, g=g, flowing=flowing)
