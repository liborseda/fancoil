"""Generic moving-parcel heat exchanger: the separable core of the package.

This is the mixed-mesh finite volume method of Dostal & Havlena (ICCA 2016;
Mathematics 9(20) 2609, 2021), generalised so that one engine serves fan
coils, radiators and floor-heating loops:

* the water is a train of N well-mixed parcels that moves through a fixed mesh
  of M body cells. Transport is exact: temperature fronts travel at the water
  velocity and are not smeared by numerical diffusion;
* every body cell holds the same small thermal network of K nodes (a fin
  block, a radiator strip, the layers of a floor). Node 0 exchanges heat with
  the water; links connect the nodes inside a cell;
* any node may exchange heat with S sinks at prescribed temperatures (room
  air, mean radiant temperature, the space below a floor, ...). The sink
  conductances are given per cell and per step, so a device model can make
  them depend on air flow, on temperatures (radiators: dT**(n-1)) or on
  anything else.

Geometry, in "slot" units along the flow path (slot k spans [k, k+1]):

* parcel i (i = 0..N) spans [i - 1 + p, i + p], where p in [0, 1) is the phase
  of the parcel train. Parcel 0 is entering, parcel N leaving. Only water
  inside the exchanger is part of the model: the entering parcel holds the
  fraction p that has entered, the leaving parcel the fraction 1 - p still
  inside (it drains at its own temperature, the outlet temperature);
* when p reaches 1 the train is re-indexed;
* body cell j covers slots [j*n, (j+1)*n) with n = parcels_per_cell.

The entering parcel is carried as H = p * T. Between two re-indexings the
system is then linear with a matrix that depends linearly on p,
dz/dt = (A1 + p(t) A2) z, and each segment is integrated with a Magnus
exponential (order 1 is the scheme of the 2021 paper, order 2 adds the
commutator term, on segments short enough for it to help: dt times the
fastest rate of the system below `magnus_limit`). The phase is a state, so a step may end anywhere between two
re-indexings, and zero flow needs no special treatment.

Optionally ("steady-state correction", the key idea of the 2021 paper) an
affine term is added to every segment so that the discrete model reproduces
the exact steady state of the continuous model, including the outlet
temperature, even with very few parcels (see `core.steady`).

This module depends on NumPy only and knows nothing about any device.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .expm import expm
from .steady import SteadyProfile, steady_profile


@dataclass(frozen=True)
class BodyNetwork:
    """Thermal network of the body, identical in every cell.

    capacities : heat capacity of every node, summed over the whole exchanger [J/K]
    links      : (a, b, conductance) between nodes a and b, summed over the
                 whole exchanger [W/K]
    names      : optional node names
    Node 0 is the node in contact with the water.
    """

    capacities: tuple
    links: tuple = ()
    names: tuple = ()

    @property
    def K(self) -> int:
        return len(self.capacities)

    def laplacian(self) -> np.ndarray:
        K = self.K
        L = np.zeros((K, K))
        for a, b, g in self.links:
            L[a, a] += g
            L[b, b] += g
            L[a, b] -= g
            L[b, a] -= g
        return L

    @staticmethod
    def single(capacity: float) -> "BodyNetwork":
        return BodyNetwork(capacities=(float(capacity),))


@dataclass
class CoreStep:
    Q: np.ndarray  # mean heat rate to every sink over the step [W], shape (S,)
    T_out: float  # mean outlet water temperature over the step (outlet-end water if no flow)
    exits: list = field(default_factory=list)  # (time, temperature) of parcels that finished leaving


class ParcelExchanger:
    """Water parcels over a fixed chain of body cells with K-node networks and S sinks."""

    def __init__(
        self,
        water_mass: float,
        body: BodyNetwork,
        n_sinks: int = 1,
        n_parcels: int = 20,
        parcels_per_cell: int = 1,
        cp_water: float = 4180.0,
        magnus_order: int = 2,
        ss_correction: bool = True,
        magnus_limit: float = 1.0,
    ):
        if n_parcels < 1 or parcels_per_cell < 1 or n_parcels % parcels_per_cell:
            raise ValueError("n_parcels must be a positive multiple of parcels_per_cell")
        if magnus_order not in (1, 2):
            raise ValueError("magnus_order must be 1 or 2")
        if n_sinks < 1:
            raise ValueError("at least one sink is needed")
        if min(body.capacities) <= 0:
            raise ValueError("every body node needs a positive heat capacity")
        self.water_mass = float(water_mass)
        self.cp_water = float(cp_water)
        self.body = body
        self.N = n_parcels
        self.nwb = parcels_per_cell
        self.M = n_parcels // parcels_per_cell
        self.K = body.K
        self.S = n_sinks
        self.magnus_order = magnus_order
        self.magnus_limit = float(magnus_limit)
        self.ss_correction = ss_correction
        self._C = np.asarray(body.capacities, dtype=float)
        self._L = body.laplacian()

        N, M, K, S = self.N, self.M, self.K, self.S
        # state: [H, T_1..T_N, body (M*K, cell-major), sinks (S), T_in, E (S), F]
        #   H  = p * T_0, entering parcel
        #   sinks, T_in: inputs held constant over a segment
        #   E  = heat to each sink during the segment [J]
        #   F  = time integral of the outlet temperature during the segment [K s]
        b0 = N + 1
        self.ib = slice(b0, b0 + M * K)
        self.ib0 = b0 + K * np.arange(M)  # node 0 of every cell
        self.isk = slice(b0 + M * K, b0 + M * K + S)
        self.iwi = b0 + M * K + S
        self.ie = slice(self.iwi + 1, self.iwi + 1 + S)
        self.iF = self.iwi + 1 + S
        self.n = self.iF + 1

        o1 = np.zeros((N + 1, M))  # overlap parcel/body cell at p = 0
        o2 = np.zeros((N + 1, M))  # d(overlap)/dp
        for i in range(1, N + 1):
            o1[i, (i - 1) // self.nwb] += 1.0
            o2[i, (i - 1) // self.nwb] -= 1.0
        for i in range(0, N):
            o2[i, i // self.nwb] += 1.0
        self._o1, self._o2 = o1, o2
        self._cache: dict = {}
        self._profiles: dict = {}
        self._mats: dict = {}
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self, T_water=20.0, T_body=None) -> None:
        """Set initial temperatures: scalars or N+1 water values (index 0, the empty
        entering parcel, is ignored); body as a scalar, (K,), (M,) or (M, K) values
        (default: the water temperature of the cell)."""
        z = np.zeros(self.n)
        tw = np.broadcast_to(np.asarray(T_water, dtype=float), (self.N + 1,))
        z[1 : self.N + 1] = tw[1:]
        if T_body is None:
            cell_water = tw[1 :: self.nwb][: self.M]
            tb = np.repeat(cell_water[:, None], self.K, axis=1)
        else:
            tb = np.asarray(T_body, dtype=float)
            if tb.ndim == 1 and tb.shape[0] == self.M and self.M != self.K:
                tb = np.repeat(tb[:, None], self.K, axis=1)
            tb = np.broadcast_to(tb, (self.M, self.K))
        z[self.ib] = tb.ravel()
        z[self.iwi] = tw[-1]
        self.z = z
        self.phase = 0.0
        self.time = 0.0
        self.energy_in = 0.0  # water energy brought in [J] (relative to 0 degC)
        self.energy_out = 0.0  # water energy carried out [J]
        self.energy_to_sinks = np.zeros(self.S)  # heat delivered to every sink [J]

    def steady(self, m_w: float, ua_wb: float, g) -> SteadyProfile:
        """Exact steady state of the continuous model for this flow and these conductances."""
        g = self._check_g(g)
        return steady_profile(self.N, self.nwb, max(float(m_w), 0.0) * self.cp_water, ua_wb, self._L, g)

    def reset_steady(self, m_w: float, T_in: float, T_sinks, ua_wb: float, g) -> None:
        """Start from the exact steady state for constant inputs (at phase 0).

        With the steady-state correction this is a fixed point of the model;
        without it the model settles to its own, slightly different, steady state.
        """
        self.reset(T_in)
        prof = self.steady(m_w, ua_wb, g)
        u = self._inputs(T_in, T_sinks)
        self.z = self._ss_matrix(prof, 0.0, 0.0) @ u

    def snapshot(self) -> tuple:
        """Everything that `advance` changes, for `restore`."""
        return (self.z.copy(), self.phase, self.time, self.energy_in, self.energy_out, self.energy_to_sinks.copy())

    def restore(self, snap: tuple) -> None:
        z, self.phase, self.time, self.energy_in, self.energy_out, e = snap
        self.z = z.copy()
        self.energy_to_sinks = e.copy()

    @property
    def parcel_mass(self) -> float:
        return self.water_mass / self.N

    @property
    def C_water(self) -> float:
        return self.water_mass * self.cp_water

    @property
    def T_water(self) -> np.ndarray:
        """Temperature of the water in every parcel (entering parcel: the part that has
        entered; while it is empty, the last inlet temperature)."""
        t = self.z[: self.N + 1].copy()
        t[0] = self.z[0] / self.phase if self.phase > 1e-9 else self.z[self.iwi]
        return t

    @property
    def T_nodes(self) -> np.ndarray:
        """Body node temperatures, shape (M, K)."""
        return self.z[self.ib].reshape(self.M, self.K).copy()

    @property
    def T_outlet(self) -> float:
        """Temperature of the water at the outlet end."""
        return float(self.z[self.N])

    def parcel_positions(self) -> np.ndarray:
        """Normalised position (0 = inlet, 1 = outlet) of every parcel centre."""
        return (np.arange(self.N + 1) - 0.5 + self.phase) / self.N

    def inside_fraction(self) -> np.ndarray:
        """Fraction of each parcel that is inside the exchanger."""
        f = np.ones(self.N + 1)
        f[0] = self.phase
        f[-1] = 1.0 - self.phase
        return f

    def stored_energy(self) -> float:
        """Energy of the water inside and of the body, relative to 0 degC [J]."""
        z, N = self.z, self.N
        water = z[0] + z[1:N].sum() + (1.0 - self.phase) * z[N]
        body = (self.T_nodes * (self._C / self.M)[None, :]).sum()
        return self.C_water / N * water + body

    # --------------------------------------------------------------- matrices
    def _check_g(self, g) -> np.ndarray:
        g = np.asarray(g, dtype=float)
        if g.shape != (self.M, self.K, self.S):
            g = np.broadcast_to(g, (self.M, self.K, self.S))
        return g

    def _inputs(self, T_in, T_sinks) -> np.ndarray:
        ts = np.broadcast_to(np.asarray(T_sinks, dtype=float), (self.S,))
        return np.concatenate([[float(T_in)], ts])

    def _matrices(self, m_w: float, ua_wb: float, g: np.ndarray):
        N, M, K, S = self.N, self.M, self.K, self.S
        C = self._C
        b_l = ua_wb / self.C_water  # parcel rate: (UA_wb/N) / (C_w/N)
        g_b = ua_wb / C[0] * M / N  # node-0 rate per unit overlap: (UA_wb/N) / (C_0/M)
        p_dot = m_w / self.parcel_mass
        o1, o2 = self._o1, self._o2
        ib0 = self.ib0
        a1 = np.zeros((self.n, self.n))
        a2 = np.zeros((self.n, self.n))
        # entering parcel, H = p T0:  dH/dt = p_dot Twi + b_l (p Tb_0 - H)
        a1[0, 0] = -b_l
        a1[0, self.iwi] = p_dot
        a2[0, ib0[0]] = b_l
        # parcels fully inside
        if N > 1:
            rows = np.arange(1, N)
            a1[np.ix_(rows, ib0)] = b_l * o1[1:N]
            a2[np.ix_(rows, ib0)] = b_l * o2[1:N]
            a1[rows, rows] -= b_l
        # leaving parcel (inside part only; outflow does not change its temperature)
        a1[N, ib0[-1]] = b_l
        a1[N, N] = -b_l
        # node 0 of the body cells <-> water
        cols = np.arange(1, N + 1)
        a1[np.ix_(ib0, cols)] = g_b * o1[1:].T
        a2[np.ix_(ib0, cols)] = g_b * o2[1:].T
        a1[ib0[0], 0] += g_b  # g_b * p * T0 = g_b * H
        a1[ib0, ib0] -= g_b * self.nwb
        # links inside every cell
        if K > 1:
            blk = -self._L / C[:, None]
            for j in range(M):
                s = slice(N + 1 + j * K, N + 1 + (j + 1) * K)
                a1[s, s] += blk
        # sinks
        body = np.arange(self.ib.start, self.ib.stop)
        rate = g * M / C[None, :, None]  # (M, K, S)
        a1[body, body] -= rate.sum(axis=2).ravel()
        isk = np.arange(self.isk.start, self.isk.stop)
        a1[np.ix_(body, isk)] += rate.reshape(M * K, S)
        # integrals
        ie = np.arange(self.ie.start, self.ie.stop)
        a1[np.ix_(ie, body)] = g.reshape(M * K, S).T
        a1[ie, isk] -= g.reshape(M * K, S).sum(axis=0)
        a1[self.iF, N] = 1.0
        rho = float(np.max(np.abs(np.diag(a1))))  # fastest rate [1/s]
        return a1, a2, rho

    def _ss_matrix(self, prof: SteadyProfile, phase: float, elapsed: float) -> np.ndarray:
        """Exact steady state at a given phase as a matrix X with  state = X @ u."""
        N, M, K, S = self.N, self.M, self.K, self.S
        X = np.zeros((self.n, 1 + S))
        X[: N + 1] = prof.parcels(phase)
        body = prof.body()  # (M, K, 1+S)
        X[self.ib] = body.reshape(M * K, 1 + S)
        for s in range(S):
            X[self.isk.start + s, 1 + s] = 1.0
        X[self.iwi, 0] = 1.0
        X[self.ie] = prof.sink_heat() * elapsed
        X[self.iF] = prof.outlet() * elapsed
        return X

    def _profile(self, m_w, ua_wb, g, key):
        pkey = (m_w, ua_wb, key) if key is not None else None
        prof = self._profiles.get(pkey) if pkey is not None else None
        if prof is None:
            prof = steady_profile(self.N, self.nwb, m_w * self.cp_water, ua_wb, self._L, g)
            if pkey is not None:
                if len(self._profiles) > 64:
                    self._profiles.clear()
                self._profiles[pkey] = prof
        return prof

    def _propagator(self, dt, p0, p1, m_w, ua_wb, g, key):
        full = p0 == 0.0 and p1 == 1.0
        ckey = (dt, m_w, ua_wb, key) if (full and key is not None) else None
        if ckey is not None and ckey in self._cache:
            return self._cache[ckey]
        mkey = (m_w, ua_wb, key) if key is not None else None
        mats = self._mats.get(mkey) if mkey is not None else None
        if mats is None:
            mats = self._matrices(m_w, ua_wb, g)
            if mkey is not None:
                if len(self._mats) > 64:
                    self._mats.clear()
                self._mats[mkey] = mats
        a1, a2, rho = mats
        omega = dt * (a1 + 0.5 * (p0 + p1) * a2)
        if self.magnus_order == 2 and p1 != p0 and dt * rho <= self.magnus_limit:
            # The Magnus series converges only for dt * |A| below about pi; on
            # longer (stiff) segments the commutator term does harm, and the
            # first-order exponential, which keeps the model's structure, is used.
            omega -= dt * dt / 12.0 * (p1 - p0) * (a1 @ a2 - a2 @ a1)
        phi = expm(omega)
        d = None
        if self.ss_correction and m_w > 0:
            prof = self._profile(m_w, ua_wb, g, key)
            d = self._ss_matrix(prof, p1, dt) - phi @ self._ss_matrix(prof, p0, 0.0)
        out = (phi, d)
        if ckey is not None:
            if len(self._cache) > 128:
                self._cache.clear()
            self._cache[ckey] = out
        return out

    # ------------------------------------------------------------- stepping
    def advance(self, dt: float, m_w: float, T_in: float, T_sinks, ua_wb: float, g, cache_key=None) -> CoreStep:
        """Advance by dt seconds with inputs and conductances held constant.

        m_w      : water mass flow [kg/s] (negative values are treated as zero)
        T_in     : water inlet temperature
        T_sinks  : temperatures of the S sinks
        ua_wb    : water-to-body conductance of the whole exchanger [W/K]
        g        : conductances from the body nodes to the sinks, per cell, (M, K, S) [W/K]
        cache_key: hashable identity of g (and of nothing else that changes), to
                   reuse propagators of whole parcel shifts; None disables caching.
        """
        if dt <= 0:
            raise ValueError("dt must be positive")
        m_w = max(float(m_w), 0.0)
        g = self._check_g(g)
        u = self._inputs(T_in, T_sinks)
        m_e = self.parcel_mass
        N = self.N
        remaining = dt
        energy = np.zeros(self.S)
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
            phi, d = self._propagator(seg, self.phase, p1, m_w, ua_wb, g, cache_key)
            z = self.z
            z[self.isk] = u[1:]
            z[self.iwi] = u[0]
            z[self.ie] = 0.0
            z[self.iF] = 0.0
            z = phi @ z
            if d is not None:
                z += d @ u
            energy += z[self.ie]
            outlet_integral += z[self.iF]
            self.energy_in += m_w * seg * self.cp_water * u[0]
            self.energy_out += m_w * self.cp_water * z[self.iF]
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
        self.energy_to_sinks += energy
        t_out = outlet_integral / dt if m_w > 0 else self.z[N]
        return CoreStep(energy / dt, float(t_out), exits)


class ConductanceHold:
    """Hold state-dependent sink conductances until they drift by more than rtol.

    Laws such as q ~ dT**n give conductances that change a little every step,
    so every step would need new matrix exponentials. Feeding the exchanger
    the held g, with the key that names it, lets it reuse the propagators of
    whole parcel shifts until the conductances have moved by more than rtol
    (relative, largest over all cells and sinks). rtol = 0 refreshes them
    every step and passes no key.
    """

    def __init__(self, rtol: float = 0.0):
        self.rtol = float(rtol)
        self.g: np.ndarray | None = None
        self.key = None
        self.refreshes = 0

    def reset(self) -> None:
        self.g = None
        self.key = None

    def __call__(self, g) -> tuple:
        g = np.asarray(g, dtype=float)
        if self.rtol > 0 and self.g is not None and self.g.shape == g.shape:
            held = self.g
            pos = held > 0
            if np.array_equal(pos, g > 0):
                if not pos.any() or np.max(np.abs(g[pos] - held[pos]) / held[pos]) <= self.rtol:
                    return held, self.key
        self.refreshes += 1
        self.g = g.copy()
        self.key = ("held", id(self), self.refreshes) if self.rtol > 0 else None
        return self.g, self.key
