"""Glue between house.html and fancoil.building (runs inside Pyodide, in a web worker).

The page sends JSON text and gets JSON text back:
    load(spec)              -> zones, parameters, circuits, plan for drawing
    circuits(params)        -> derived pipe data (lengths, UA, ...), cheap
    run(params, scenario)   -> time series of every room, circuit and heat loss
"""

import json
import math

import numpy as np

from fancoil.building import Building

SPEC = None
_cache = {"key": None, "b": None}
DT = 600.0  # step [s]
MAX_POINTS = 1500


def _r(a, d=2):
    return [None if not math.isfinite(v) else round(float(v), d) for v in a]


def load(spec_json: str) -> str:
    global SPEC
    SPEC = json.loads(spec_json)
    _cache.update(key=None, b=None)
    return json.dumps({
        "name": SPEC.get("name", ""),
        "zones": SPEC["zones"],
        "params": SPEC.get("params", {}),
        "boundaries": SPEC["boundaries"],
        "gains": SPEC.get("gains", []),
        "circuits": [{"id": c["id"], "label": c.get("label", c["id"]), "zones": [s["zone"] for s in c["segments"]]}
                     for c in SPEC.get("circuits", [])],
        "plan": SPEC.get("plan", {}),
        "notes": SPEC.get("notes", []),
        "manifolds": SPEC.get("manifolds", {}),
    })


def _building(params_json: str) -> Building:
    if _cache["key"] != params_json:
        _cache["b"] = Building(SPEC, json.loads(params_json))
        _cache["key"] = params_json
    return _cache["b"]


def circuits(params_json: str) -> str:
    b = Building(SPEC, json.loads(params_json))  # no model assembly: only the pipe data
    return json.dumps([{
        "id": c.id, "label": c.label, "zones": c.zones, "area": c.area, "length": c.length, "feed": c.feed,
        "flow": c.flow_lpm, "volume": c.water_volume, "velocity": c.velocity, "reynolds": c.reynolds,
        "UA": c.UA, "NTU": c.NTU if math.isfinite(c.NTU) else None,
    } for c in b.circuits])


def run(params_json: str, scenario_json: str) -> str:
    b = _building(params_json)
    s = json.loads(scenario_json)
    T = {bd["id"]: float(s["T"].get(bd["id"], bd.get("default", 0.0))) for bd in SPEC["boundaries"]}
    gains = {g: float(s.get("gains", {}).get(g, 0.0)) for g in b.gains}
    r = b.simulate(float(s["days"]), DT, T, float(s["T_init"]), t_on_h=float(s["t_on"]),
                   t_off_h=None if s.get("t_off") in (None, "") else float(s["t_off"]),
                   supply=(float(s["T_supply"]), float(s.get("ramp", 0.0)), float(s.get("T_max", s["T_supply"]))),
                   gains=gains, T_out_amp=float(s.get("T_out_amp", 0.0)), init=s.get("init", "steady"))
    n = len(r["t_h"])
    stride = max(1, math.ceil(n / MAX_POINTS))
    idx = list(range(0, n, stride))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    Y = r["Y"][idx]
    names = r["names"]
    col = {k: i for i, k in enumerate(names)}
    zones = {}
    for z in b.zones:
        zones[z] = {k: _r(Y[:, col[f"{z}.{k}"]]) for k in ("air", "op", "floor", "wall", "ceiling") if f"{z}.{k}" in col}
    circ = {c.id: {"Q": _r(Y[:, col[f"{c.id}.Q"]], 0), "T_return": _r(Y[:, col[f"{c.id}.T_return"]])} for c in b.circuits}
    loss_cols = [i for k, i in col.items() if k.startswith("loss.")]
    losses = {k[5:]: _r(Y[:, i], 0) for k, i in col.items() if k.startswith("loss.")}
    U = r["U"][idx]
    i_s = len(b.boundaries)
    # steady state if the last inputs stayed forever, and the heat needed to hold 20 degC
    u_end = r["U"][-1]
    on_end = bool(r["heating"][-1])
    y_ss = b.outputs(b.steady(u_end, on_end), u_end, on_end)
    ss = {z: {k: round(float(y_ss[col[f"{z}.{k}"]]), 2) for k in ("air", "floor", "wall") if f"{z}.{k}" in col}
          for z in b.zones}
    u20 = b.u(T, 0.0)
    _, Q20 = b.steady_air(u20, float(s.get("T_set", 20.0)), heating=False)
    return json.dumps({
        "t_h": _r(np.asarray(r["t_h"])[idx], 3),
        "heating": [bool(v) for v in np.asarray(r["heating"])[idx]],
        "T_out": _r(U[:, b.boundaries.index("outdoor")] if "outdoor" in b.boundaries else U[:, 0]),
        "T_supply": _r(np.where(np.asarray(r["heating"])[idx], U[:, i_s], np.nan)),
        "zones": zones,
        "circuits": circ,
        "Q_floor": _r(Y[:, col["Q_floor"]], 0),
        "Q_loss": _r(Y[:, loss_cols].sum(axis=1), 0),
        "losses": losses,
        "steady": {"zones": ss, "Q_floor": round(float(y_ss[col["Q_floor"]])),
                   "Q_loss": round(float(sum(y_ss[i] for i in loss_cols)))},
        "need20": {z: round(float(q)) for z, q in zip(b.zones, Q20)},
        "states": b.n_states,
        "dt": DT * stride,
    })
