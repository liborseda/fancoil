"""Glue between the browser page and the fancoil engine (runs inside Pyodide).

The page owns one Sim. It holds the main model (moving parcels) and, optionally,
a comparison model that gets the same inputs every step.
"""

import math

import numpy as np

import fancoil as fc

PARAMS = fc.dostal2021_fcu()


def _f(x):
    x = float(x)
    return x if math.isfinite(x) else float("nan")


def _make(kind, n, ss_correction):
    if kind == "parcels":
        return fc.ParcelCoil(PARAMS, int(n), ss_correction=bool(ss_correction))
    if kind == "fvm_vanleer":
        return fc.FVMCoil(PARAMS, int(n), limiter="vanleer")
    if kind == "fvm_upwind":
        return fc.FVMCoil(PARAMS, int(n), limiter="upwind")
    raise ValueError(f"unknown model kind {kind!r}")


def _segments(model):
    """Water and body temperatures as piecewise-constant profiles along the tube:
    (water_edges, water_T, body_edges, body_T), positions normalised to [0, 1]."""
    if isinstance(model, fc.ParcelCoil):
        n, p = model.N, model.phase
        we = np.concatenate(([0.0], (np.arange(n) + p) / n, [1.0]))
        be = np.arange(model.M + 1) / model.M
    else:
        we = be = np.arange(model.N + 1) / model.N
    return we, model.T_water, be, model.T_body


def _load(model, source):
    """Set `model` to the temperature profiles of `source` (by interpolation)."""
    we, wt, be, bt = _segments(source)
    keep = np.diff(we) > 1e-9
    wc, wt = (0.5 * (we[:-1] + we[1:]))[keep], np.asarray(wt)[keep]
    bc = 0.5 * (be[:-1] + be[1:])
    if isinstance(model, fc.ParcelCoil):
        cw = (np.arange(model.N + 1) - 0.5) / model.N
        cb = (np.arange(model.M) + 0.5) / model.M
    else:
        cw = cb = (np.arange(model.N) + 0.5) / model.N
    model.reset(np.interp(cw, wc, wt), np.interp(cb, bc, bt))
    model.time = source.time


class Sim:
    def __init__(self, n_parcels=20, ss_correction=True, T0=20.0):
        self.ghost = None
        self.ghost_spec = None
        self.coil = _make("parcels", n_parcels, ss_correction)
        self.coil.reset(float(T0))

    # --------------------------------------------------------------- setup
    def meta(self):
        return {"m_water": PARAMS.m_water, "cv_air": PARAMS.cv_air, "cp_water": PARAMS.cp_water}

    def rebuild(self, n_parcels, ss_correction, T0):
        """Fresh main model (and comparison model) with everything at T0."""
        self.coil = _make("parcels", n_parcels, ss_correction)
        self.coil.reset(float(T0))
        if self.ghost_spec:
            self.ghost = _make(*self.ghost_spec)
            self.ghost.reset(float(T0))

    def reset_steady(self, m_kgh, v_m3h, t_wi, t_ai):
        """Both models start from the exact steady state for these inputs."""
        args = (float(m_kgh) / 3600.0, float(v_m3h) / 3600.0, float(t_wi), float(t_ai))
        self.coil.reset_steady(*args)
        self.coil.time = 0.0
        if self.ghost is not None:
            self.ghost.reset_steady(*args)
            self.ghost.time = 0.0

    def resample(self, n_parcels, ss_correction):
        """Switch the main model's parcel count or correction, keeping its temperatures."""
        new = _make("parcels", n_parcels, ss_correction)
        _load(new, self.coil)
        self.coil = new

    def set_ghost(self, kind, n, ss_correction):
        """Start a comparison model from the main model's current temperatures."""
        if kind == "none":
            self.ghost, self.ghost_spec = None, None
            return
        self.ghost_spec = (kind, int(n), bool(ss_correction))
        self.ghost = _make(*self.ghost_spec)
        _load(self.ghost, self.coil)

    # --------------------------------------------------------------- stepping
    def step(self, dt, m_kgh, v_m3h, t_wi, t_ai):
        m_w, v_a = float(m_kgh) / 3600.0, float(v_m3h) / 3600.0
        t_wi, t_ai = float(t_wi), float(t_ai)
        r = self.coil.advance(float(dt), m_w, v_a, t_wi, t_ai)
        g = self.ghost.advance(float(dt), m_w, v_a, t_wi, t_ai) if self.ghost is not None else None
        return self._pack((r.Q, r.T_wo, r.T_ao), g and (g.Q, g.T_wo, g.T_ao), m_w, v_a, t_wi, t_ai)

    def snapshot(self, m_kgh, v_m3h, t_wi, t_ai):
        """Current values without advancing (used while paused)."""
        m_w, v_a = float(m_kgh) / 3600.0, float(v_m3h) / 3600.0
        t_wi, t_ai = float(t_wi), float(t_ai)

        def now(model):
            q = model.heat_rate(v_a, t_ai)
            return q, model.T_outlet, PARAMS.air_outlet_temperature(q, v_a, t_ai)

        g = now(self.ghost) if self.ghost is not None else None
        return self._pack(now(self.coil), g, m_w, v_a, t_wi, t_ai)

    def _pack(self, main, ghost, m_w, v_a, t_wi, t_ai):
        c = self.coil
        s = fc.steady_state(PARAMS, m_w, v_a, t_wi, t_ai)
        out = {
            "t": _f(c.time), "Q": _f(main[0]), "Two": _f(main[1]), "Tao": _f(main[2]),
            "phase": _f(c.phase), "N": c.N, "M": c.M, "Tout": _f(c.T_outlet),
            "Tw": [_f(x) for x in c.T_water], "Tb": [_f(x) for x in c.T_body],
            "Qss": _f(s.Q), "Twoss": _f(s.T_wo), "Taoss": _f(s.T_ao),
            "NTU": _f(s.NTU) if math.isfinite(s.NTU) else -1.0, "r": _f(s.body_ratio),
            "ghost": None,
        }
        if ghost is not None:
            we, wt, be, bt = _segments(self.ghost)
            out["ghost"] = {
                "Q": _f(ghost[0]), "Two": _f(ghost[1]), "Tao": _f(ghost[2]),
                "we": [_f(x) for x in we], "wt": [_f(x) for x in wt],
                "be": [_f(x) for x in be], "bt": [_f(x) for x in bt],
            }
        return out
