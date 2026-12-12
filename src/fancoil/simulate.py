"""Run a model over input time series."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Result:
    t: np.ndarray
    Q: np.ndarray  # mean heat rate over the interval ending at t [W]
    T_wo: np.ndarray  # mean water outlet temperature over that interval [degC]
    T_ao: np.ndarray  # mean air outlet temperature [degC]
    inputs: dict
    T_water: np.ndarray | None = None
    T_body: np.ndarray | None = None
    phase: np.ndarray | None = None
    exits: list = field(default_factory=list)
    energy: dict = field(default_factory=dict)


def _series(x, n):
    x = np.asarray(x, dtype=float)
    return np.full(n, float(x)) if x.ndim == 0 else x


def _parcel_outlet_temperature(model, m_w, dt, exits, fallback, phase0=0.0):
    """Energy-consistent mean outlet temperature for the parcel model.

    Each parcel leaves the coil while the cumulative outflow advances by one
    parcel mass, and carries its temperature at the moment it has fully left.
    Water leaving during a step therefore belongs to known parcels; the mean
    outlet temperature of the step is the mass-weighted mean of their
    temperatures.

    The parcel still leaving at the end of the run has no exit temperature
    yet; water attributed to it gets the last known exit temperature (held,
    like the staircase output of the original code). For parcels whose exit
    was interrupted by a period of zero flow the attribution is not
    meaningful, and the instantaneous value (`fallback`, temperature of the
    parcel at the outlet) is used.
    """
    m_e = model.parcel_mass
    temps = np.array([e[1] for e in exits])
    flow = np.maximum(m_w[:-1], 0.0) * dt
    mu = np.concatenate(([0.0], np.cumsum(flow)))  # cumulative outflow at step boundaries
    # parcel j left while mu in [(j - phase0) m_e, (j + 1 - phase0) m_e]
    mu_edges = (np.arange(len(temps) + 1) - phase0) * m_e
    cum = np.concatenate(([0.0], np.cumsum(temps * m_e)))

    def integral(x):  # integral of T(mu) d mu from mu_edges[0]; beyond the last edge T is held
        j = np.clip(np.searchsorted(mu_edges, x, side="right") - 1, 0, len(temps) - 1)
        return cum[j] + temps[j] * (x - mu_edges[j])

    out = np.array(fallback, dtype=float)
    lo, hi = mu[:-1], mu[1:]
    usable = flow > 1e-15
    # parcels whose exit spans a stagnant period: use the instantaneous value
    stagnant = np.flatnonzero(flow <= 1e-15)
    if stagnant.size:
        j_stag = np.unique(np.searchsorted(mu_edges, mu[stagnant], side="right") - 1)
        j_stag = j_stag[(j_stag >= 0) & (j_stag < len(temps))]
        for j in j_stag:
            usable &= ~((hi > mu_edges[j]) & (lo < mu_edges[j + 1]))
    out[usable] = (integral(hi[usable]) - integral(lo[usable])) / (hi[usable] - lo[usable])
    return out


def simulate(model, t, m_w, V_a, T_wi, T_ai, record_states: bool = False) -> Result:
    """Simulate `model` on the time grid `t`.

    Inputs are scalars or arrays on the same grid, held constant (zero-order
    hold) over each interval [t[k], t[k+1]). Outputs at t[k+1] are averages
    over that interval; the values at t[0] describe the initial state.
    The model is not reset; call model.reset(...) first.
    """
    t = np.asarray(t, dtype=float)
    n = len(t)
    u = {k: _series(v, n) for k, v in dict(m_w=m_w, V_a=V_a, T_wi=T_wi, T_ai=T_ai).items()}
    q = np.empty(n)
    t_wo = np.empty(n)
    t_ao = np.empty(n)
    q[0] = model.heat_rate(u["V_a"][0], u["T_ai"][0])
    t_wo[0] = model.T_water[-1]
    t_ao[0] = u["T_ai"][0] + q[0] / (model.params.cv_air * u["V_a"][0]) if u["V_a"][0] > 0 else np.nan
    states_w, states_b, phases = [], [], []
    if record_states:
        states_w.append(model.T_water)
        states_b.append(model.T_body)
        phases.append(getattr(model, "phase", 0.0))
    exits = []
    e0 = model.stored_energy()
    phase0 = getattr(model, "phase", 0.0)
    e_in0, e_out0 = getattr(model, "energy_in", 0.0), getattr(model, "energy_out", 0.0)
    e_in = e_out = e_air = 0.0
    cp = model.params.cp_water
    for k in range(n - 1):
        dt = t[k + 1] - t[k]
        r = model.advance(dt, u["m_w"][k], u["V_a"][k], u["T_wi"][k], u["T_ai"][k])
        q[k + 1], t_wo[k + 1], t_ao[k + 1] = r.Q, r.T_wo, r.T_ao
        e_air += r.Q * dt
        e_in += u["m_w"][k] * dt * cp * u["T_wi"][k]
        e_out += u["m_w"][k] * dt * cp * r.T_wo
        exits.extend(r.exits)
        if record_states:
            states_w.append(model.T_water)
            states_b.append(model.T_body)
            phases.append(getattr(model, "phase", 0.0))
    if hasattr(model, "parcel_mass") and exits:
        t_wo[1:] = _parcel_outlet_temperature(model, u["m_w"], np.diff(t), exits, t_wo[1:], phase0)
        va = u["V_a"][:-1]
        with np.errstate(divide="ignore", invalid="ignore"):
            t_ao[1:] = np.where(va > 0, u["T_ai"][:-1] + q[1:] / (model.params.cv_air * va), np.nan)
    res = Result(t, q, t_wo, t_ao, u, exits=exits)
    if hasattr(model, "energy_in"):
        # the parcel model keeps exact books: whole parcels enter and leave
        e_in, e_out = model.energy_in - e_in0, model.energy_out - e_out0
    res.energy = dict(stored_start=e0, stored_end=model.stored_energy(), water_in=e_in, water_out=e_out, to_air=e_air)
    if record_states:
        res.T_water = np.array(states_w)
        res.T_body = np.array(states_b)
        res.phase = np.array(phases)
    return res
