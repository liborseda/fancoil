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
    t_wo[0] = getattr(model, "T_outlet", model.T_water[-1])
    t_ao[0] = u["T_ai"][0] + q[0] / (model.params.cv_air * u["V_a"][0]) if u["V_a"][0] > 0 else np.nan
    states_w, states_b, phases = [], [], []
    if record_states:
        states_w.append(model.T_water)
        states_b.append(model.T_body)
        phases.append(getattr(model, "phase", 0.0))
    exits = []
    e0 = model.stored_energy()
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
    res = Result(t, q, t_wo, t_ao, u, exits=exits)
    if hasattr(model, "energy_in"):
        # the parcel model integrates the inlet and outlet enthalpy flows itself
        e_in, e_out = model.energy_in - e_in0, model.energy_out - e_out0
    res.energy = dict(stored_start=e0, stored_end=model.stored_energy(), water_in=e_in, water_out=e_out, to_air=e_air)
    if record_states:
        res.T_water = np.array(states_w)
        res.T_body = np.array(states_b)
        res.phase = np.array(phases)
    return res
