"""Glue between the browser page and the fancoil engine (runs inside Pyodide)."""

import math

import numpy as np

import fancoil as fc

PARAMS = fc.dostal2021_fcu()


def _f(x):
    x = float(x)
    return x if math.isfinite(x) else float("nan")


class Sim:
    def __init__(self, n_parcels=12, ss_correction=True, T0=20.0):
        self.rebuild(n_parcels, ss_correction, T0)

    def rebuild(self, n_parcels, ss_correction, T0):
        self.coil = fc.ParcelCoil(PARAMS, int(n_parcels), ss_correction=bool(ss_correction))
        self.coil.reset(float(T0))

    def resample(self, n_parcels, ss_correction):
        """Switch to another parcel count (or correction setting), carrying the
        current temperature profiles over by interpolation."""
        old = self.coil
        keep = old.inside_fraction() > 1e-6
        xw = np.clip(old.parcel_positions()[keep], 0.0, 1.0)
        tw = old.T_water[keep]
        xb = (np.arange(old.M) + 0.5) / old.M
        new = fc.ParcelCoil(PARAMS, int(n_parcels), ss_correction=bool(ss_correction))
        cw = (np.arange(new.N + 1) - 0.5) / new.N
        cb = (np.arange(new.M) + 0.5) / new.M
        new.reset(T_water=np.interp(cw, xw, tw), T_body=np.interp(cb, xb, old.T_body))
        new.time = old.time
        self.coil = new

    def info(self):
        p = PARAMS
        return [p.m_water, p.C_body, p.cp_water, p.cv_air, self.coil.N, self.coil.M]

    def step(self, dt, m_kgh, v_m3h, t_wi, t_ai):
        """Advance dt seconds. Returns a flat list:
        [time, Q, T_wo, T_ao, phase, Q_ss, T_wo_ss, T_ao_ss, UA_wb, UA_ba, T_outlet,
         T_water[0..N], T_body[0..M-1]]
        """
        c = self.coil
        m_w, v_a = float(m_kgh) / 3600.0, float(v_m3h) / 3600.0
        r = c.advance(float(dt), m_w, v_a, float(t_wi), float(t_ai))
        return self._pack(r.Q, r.T_wo, r.T_ao, m_w, v_a, t_wi, t_ai)

    def snapshot(self, m_kgh, v_m3h, t_wi, t_ai):
        c = self.coil
        m_w, v_a = float(m_kgh) / 3600.0, float(v_m3h) / 3600.0
        q = c.heat_rate(v_a, float(t_ai))
        return self._pack(q, c.T_outlet, PARAMS.air_outlet_temperature(q, v_a, float(t_ai)), m_w, v_a, t_wi, t_ai)

    def _pack(self, q, t_wo, t_ao, m_w, v_a, t_wi, t_ai):
        c = self.coil
        s = fc.steady_state(PARAMS, m_w, v_a, float(t_wi), float(t_ai))
        head = [c.time, q, t_wo, t_ao, c.phase, s.Q, s.T_wo, s.T_ao, s.UA_wb, s.UA_ba, c.T_outlet]
        return [_f(x) for x in head] + [_f(x) for x in c.T_water] + [_f(x) for x in c.T_body]


def ua_curves():
    """Air-side UA, raw fit and extended, for the info panel."""
    flows = [i * 5.0 for i in range(0, 141)]
    ua = PARAMS.UA_ba
    return [flows, [ua(v / 3600) for v in flows], [ua.fit(v / 3600) for v in flows]]
