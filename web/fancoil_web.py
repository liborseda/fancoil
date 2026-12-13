"""Glue between the browser page and the fancoil engine (runs inside Pyodide).

The page owns one Sim. It holds the main model (moving parcels) and, optionally,
a comparison model that gets the same inputs every step.
"""

import dataclasses
import math

import numpy as np

import fancoil as fc

PUBLISHED = fc.dostal2021_fcu()
M_REF_KGH = 100.0  # water flow at which the water-side UA is quoted
V_REF_M3H = 450.0  # air flow at which the air-side UA is quoted
V_LO, V_HI = PUBLISHED.UA_ba.V_lo, PUBLISHED.UA_ba.V_hi


def _f(x):
    x = float(x)
    return x if math.isfinite(x) else float("nan")


def ua_defaults():
    """Published values in the page's terms."""
    wb = PUBLISHED.UA_wb
    return {
        "wb_ref": wb(M_REF_KGH / 3600.0), "wb_exp": wb.b,
        "ba_mode": "fit", "ba_ref": PUBLISHED.UA_ba(V_REF_M3H / 3600.0),
        "ba_exp": PUBLISHED.UA_ba.high_exponent, "natural": PUBLISHED.UA_ba.natural,
    }


def make_params(wb_ref, wb_exp, ba_mode, ba_ref, ba_exp, natural):
    """Coil parameters with heat-transfer coefficients set from the page.

    Water side: UA_wb = wb_ref * (m / 100 kg/h)**wb_exp, constant below 3 kg/h.
    Air side, "fit": the published polynomial scaled to give ba_ref at 450 m3/h,
    continued above 450 m3/h as V**ba_exp; "power": UA_ba = ba_ref * (V / 450 m3/h)**ba_exp.
    Both keep the extension below 250 m3/h (air capacity limit, free convection `natural`).
    """
    wb_exp = float(wb_exp)
    ua_wb = fc.PowerLawUA(a=float(wb_ref) / M_REF_KGH**wb_exp, b=wb_exp, x_min=3.0, unit_scale=3600.0)
    if ba_mode == "power":
        fit = fc.PowerLawUA(a=float(ba_ref) / V_REF_M3H ** float(ba_exp), b=float(ba_exp), unit_scale=3600.0)
    else:
        raw = PUBLISHED.UA_ba.fit
        k = float(ba_ref) / raw(V_REF_M3H / 3600.0)
        fit = fc.PolynomialUA(tuple(k * c for c in raw.coeffs), raw.unit_scale)
    natural = min(max(float(natural), 0.0), 0.9 * fit(V_LO))
    exponent = float(ba_exp) if ba_mode != "power" else None  # with "power" the chord exponent is ba_exp anyway
    ua_ba = fc.ExtendedAirUA(fit, V_LO, V_HI, natural=natural, cv_air=PUBLISHED.cv_air, exponent=exponent)
    return dataclasses.replace(PUBLISHED, UA_wb=ua_wb, UA_ba=ua_ba)


def _make(params, kind, n, ss_correction):
    if kind == "parcels":
        return fc.ParcelCoil(params, int(n), ss_correction=bool(ss_correction))
    if kind == "fvm_vanleer":
        return fc.FVMCoil(params, int(n), limiter="vanleer")
    if kind == "fvm_upwind":
        return fc.FVMCoil(params, int(n), limiter="upwind")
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
        self.params = PUBLISHED
        self.ghost = None
        self.ghost_spec = None
        self.coil = _make(self.params, "parcels", n_parcels, ss_correction)
        self.coil.reset(float(T0))

    # --------------------------------------------------------------- setup
    def meta(self):
        p = self.params
        return {"m_water": p.m_water, "cv_air": p.cv_air, "cp_water": p.cp_water, "ua": ua_defaults()}

    def set_ua(self, wb_ref, wb_exp, ba_mode, ba_ref, ba_exp, natural):
        """Change the heat-transfer coefficients of both models; temperatures are kept.
        Returns the free-convection value actually used (it is capped below the
        air-side UA at 250 m3/h)."""
        self.params = make_params(wb_ref, wb_exp, ba_mode, ba_ref, ba_exp, natural)
        for model in (self.coil, self.ghost):
            if model is not None:
                model.params = self.params
        return self.params.UA_ba.natural

    def ua_curves(self):
        """UA against flow for the current and the published coefficients."""
        m = np.linspace(0.0, 150.0, 121)
        v = np.linspace(0.0, 600.0, 241)
        cur, pub = self.params, PUBLISHED
        return {
            "m": m.tolist(), "v": v.tolist(),
            "wb": [cur.UA_wb(x / 3600) for x in m], "wb0": [pub.UA_wb(x / 3600) for x in m],
            "ba": [cur.UA_ba(x / 3600) for x in v], "ba0": [pub.UA_ba(x / 3600) for x in v],
            "cap": [cur.cv_air * x / 3600 for x in v],
        }

    def rebuild(self, n_parcels, ss_correction, T0):
        """Fresh main model (and comparison model) with everything at T0."""
        self.coil = _make(self.params, "parcels", n_parcels, ss_correction)
        self.coil.reset(float(T0))
        if self.ghost_spec:
            self.ghost = _make(self.params, *self.ghost_spec)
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
        new = _make(self.params, "parcels", n_parcels, ss_correction)
        _load(new, self.coil)
        self.coil = new

    def set_ghost(self, kind, n, ss_correction):
        """Start a comparison model from the main model's current temperatures."""
        if kind == "none":
            self.ghost, self.ghost_spec = None, None
            return
        self.ghost_spec = (kind, int(n), bool(ss_correction))
        self.ghost = _make(self.params, *self.ghost_spec)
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
            return q, model.T_outlet, self.params.air_outlet_temperature(q, v_a, t_ai)

        g = now(self.ghost) if self.ghost is not None else None
        return self._pack(now(self.coil), g, m_w, v_a, t_wi, t_ai)

    def _pack(self, main, ghost, m_w, v_a, t_wi, t_ai):
        c = self.coil
        s = fc.steady_state(self.params, m_w, v_a, t_wi, t_ai)
        out = {
            "t": _f(c.time), "Q": _f(main[0]), "Two": _f(main[1]), "Tao": _f(main[2]),
            "phase": _f(c.phase), "N": c.N, "M": c.M, "Tout": _f(c.T_outlet),
            "Tw": [_f(x) for x in c.T_water], "Tb": [_f(x) for x in c.T_body],
            "Qss": _f(s.Q), "Twoss": _f(s.T_wo), "Taoss": _f(s.T_ao),
            "NTU": _f(s.NTU) if math.isfinite(s.NTU) else -1.0, "r": _f(s.body_ratio),
            "UAwb": _f(s.UA_wb), "UAba": _f(s.UA_ba),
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
