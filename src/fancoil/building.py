"""Linear multi-zone building model with floor heating, fast enough for the browser.

A house is described by a spec (a dict, usually loaded from JSON): zones
(rooms), walls between a zone and a boundary or another zone, windows,
doorways, floors (with or without heating pipes) and floor-heating circuits.
Thicknesses and other numbers in the spec may be written as "$name" and are
then taken from the parameters, so that a page can change them.

Simplifications
---------------
1. Each zone is well mixed: one air node.
2. Long-wave radiation between the surfaces of a zone goes through one
   massless radiant "star" node with a constant coefficient h_r (5.13 W/m2K,
   4 eps sigma T^3 for eps = 0.9 at 20 degC, EN ISO 6946).
3. Convective coefficients are constants (EN ISO 6946): 2.5 W/m2K on walls,
   5.0 where heat flows up, 0.7 where it flows down. A heated floor uses
   h_floor, by default chosen so that h_floor + h_r matches the EN 1264 base
   characteristic q = 8.92 dT^1.1 at dT = 7 K; with the heating off the floor
   gets 0.7 (cool floor, stable air).
4. Walls, roofs and floors are one-dimensional layered RC chains
   (`core.conduction.stack`, the discretisation of the Modelica Buildings
   Library, with the number of states scaled by `state_factor`).
5. Windows and doors are massless (U value).
6. A floor-heating circuit is a chain of floor segments, one per zone it
   crosses. In each, the water exchanges heat with the node of the pipe plane
   like a heat exchanger with constant effectiveness at the given flow,
       Q = W eps (T_in - T_pipe_plane),   eps = 1 - exp(-UA / W),  W = m c,
   and leaves at T_in - Q / W. UA holds the convection inside the pipe, the
   pipe wall and the "fictitious" resistance of the pipe plane (as in
   `FloorLoop`). The time the water needs to go round (minutes) and the heat
   capacity of the water are neglected: both are small next to the hours the
   screed needs. `FloorLoop` keeps them and is used to check this.
7. An open doorway exchanges air at a rate linearised around a temperature
   difference dT_door (Brown and Solvason: V = Cd/3 W sqrt(g H^3 dT / T)).
   Each doorway with an "id" can be opened or closed on its own
   (params["doors"]); a closed door is a U value. Passages without a door
   ("always_open") stay open.
8. With the flows fixed the model is linear and time-invariant,
       C dT/dt = K T + L u,
   massless nodes are eliminated, and the rest is discretised exactly for
   inputs held over a step: x[k+1] = Phi x[k] + Gam u[k], with Phi and Gam
   from one matrix exponential. A step is then one matrix-vector product.

9. A radiator (spec "radiators": zone, EN 442 output Q_n at 75/65/20 degC and
   exponent n, convective share) is a massless exchanger to its room:
       Q = W eps (T_in - T_ref),  T_ref = c T_air + (1 - c) T_star,
   with c the convective share, which also splits Q between the air and the
   radiant star. eps = 1 - exp(-UA/W) with UA = Q_n/dT_N^n dT_ln^(n-1) (dT_N = 49.83 K), the
   EN 442 curve linearised at the supply temperature rad_T_lin and a room at
   20 degC, so the output there is the catalogue output. The water and metal
   of the radiator are neglected (minutes next to hours).

Inputs u: the boundary temperatures named in the spec, the supply water
temperature of the floor circuits ("supply") and of the radiators
("supply_rad"), and the heat gains named in the spec (W).

A boundary is "outdoor" (the default for the one with id "outdoor") or
"tempered" (a neighbour, a cellar, the ground: anything held at its own
temperature); wall surface temperatures are reported per kind: towards the
outdoors, towards tempered spaces and between rooms. Linear thermal bridges
are added as a surcharge dU_tb on the outdoor envelope (EN ISO 13789).

`design_heat_loss` gives the design heat load of every room as in EN 12831
(simplified): U A (T_int - T_boundary) for every element, the thermal-bridge
surcharge, and ventilation n V rho c (T_int - T_e).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .core.conduction import Layer, Material, stack
from .core.expm import expm
from .floor import COVERINGS as FLOOR_COVERINGS
from .floor import MATERIALS as FLOOR_MATERIALS
from .floor import fictitious_resistance, pipe_nusselt
from .radiator import DT_LM_NOMINAL

RHO_C_AIR = 1.2 * 1006.0  # [J/(m3 K)]
H_RAD = 5.13  # [W/(m2 K)]
H_WALL, H_UP, H_DOWN = 2.5, 5.0, 0.7
H_FLOOR_EN1264 = 8.92 * 7.0**0.1 - H_RAD  # about 5.7
R_SI = 1.0 / (H_WALL + H_RAD)  # inner surface resistance of a window, about 0.13

# ---------------------------------------------------------------- materials
# Typical design values (ČSN 73 0540-3, EN ISO 10456); check your own data.
MATERIALS = dict(FLOOR_MATERIALS)
MATERIALS.update({
    "solid brick": Material("solid brick", k=0.80, rho=1700.0, c=900.0),  # plná pálená cihla, zdivo
    "plaster": Material("plaster", k=0.88, rho=1800.0, c=840.0),  # vápenocementová omítka
    "gypsum board": Material("gypsum board", k=0.22, rho=750.0, c=1060.0),
    "gypsum fibre board": Material("gypsum fibre board", k=0.32, rho=1150.0, c=1100.0),
    "mineral wool light": Material("mineral wool light", k=0.038, rho=40.0, c=840.0),
    "softwood": Material("softwood", k=0.15, rho=500.0, c=1600.0),
    "OSB": Material("OSB", k=0.13, rho=650.0, c=1700.0),
    "soil": Material("soil", k=1.5, rho=2000.0, c=1500.0),  # EN ISO 13370, clay or silt
    "terrazzo": Material("terrazzo", k=1.6, rho=2300.0, c=900.0),
})
COVERINGS = dict(FLOOR_COVERINGS)
COVERINGS["terrazzo"] = (Layer(MATERIALS["terrazzo"], 0.02),)

DEFAULT_PARAMS = {
    # pipes and screed
    "spacing": 0.15,  # [m]
    "pipe_d": 0.016,  # outer diameter [m]
    "pipe_wall": 0.002,  # [m]
    "pipe_k": 0.35,  # [W/(m K)], PE-X
    "screed": "anhydrite screed",
    "screed_k": None,  # None: from the material
    "screed_thickness": 0.06,  # total [m]
    "pipe_cover": 0.0425,  # screed above the top of the pipe [m]
    # flows and heat transfer
    "flow_lpm": 1.5,  # per circuit [l/min]
    "flows": {},  # circuit id -> l/min, overrides flow_lpm
    "air_change": 0.3,  # [1/h]
    "air_factor": 1.0,  # air heat capacity multiplier (furniture)
    "h_floor": H_FLOOR_EN1264,
    "doors_open": True,
    "dT_door": 1.0,  # [K] for the linearised doorway air exchange
    "door_U": 2.0,  # closed interior door [W/(m2 K)]
    "doors": {},  # doorway id -> True (open) / False (closed), overrides doors_open
    "dU_tb": 0.0,  # thermal-bridge surcharge on the outdoor envelope [W/(m2 K)]
    "state_factor": 1.0,
    "strips": 1,  # 1: spiral (bifilar) layout, the floor of a room evenly warm; n > 1: meander, n strips in series
    # radiators
    "rad_flow_lpm": 0.5,  # per radiator [l/min]
    "rad_T_lin": 35.0,  # supply temperature the EN 442 curve is linearised at [degC]
    # water
    "cp_water": 4180.0,
    "rho_water": 994.0,
    "mu_water": 7.2e-4,
    "k_water": 0.623,
}


def _mat(name, params, materials=None) -> Material:
    if name == "screed":
        name = params["screed"]
    m = (materials or MATERIALS)[name]
    if name == params.get("screed") and params.get("screed_k"):
        m = Material(m.name, float(params["screed_k"]), m.rho, m.c)
    return m


def n_states(material: Material, thickness: float, factor: float) -> int:
    """States of a layer: the Modelica Buildings rule with its constant 3 scaled by `factor`."""
    if material.rho * material.c <= 0:
        return 0
    pi_mat = thickness * math.sqrt(material.c * material.rho / material.k)
    return max(1, int(math.ceil(factor * 3 * pi_mat / 331.4)))


def door_conductance(width: float, height: float, dT: float, Cd: float = 0.6, T: float = 293.15) -> float:
    """Air exchange through an open doorway as a conductance [W/K], linearised at dT."""
    v = Cd / 3.0 * width * math.sqrt(9.81 * height**3 * max(dT, 1e-3) / T)
    return RHO_C_AIR * v


# ---------------------------------------------------------------- network
class Network:
    """Thermal RC network: nodes with heat capacities (0: massless), conductances
    between nodes, to input temperatures, heat-flow inputs, and general linear
    terms (used for the water in the pipes)."""

    def __init__(self, inputs):
        self.inputs = list(inputs)
        self.k = {n: i for i, n in enumerate(self.inputs)}
        self.names: list[str] = []
        self.C: list[float] = []
        self._K: dict = {}
        self._L: dict = {}
        self.tags: dict = {}  # tag -> [(node, input, G)]: heat lost to boundaries, by kind

    def node(self, name: str, C: float = 0.0) -> int:
        self.names.append(name)
        self.C.append(float(C))
        return len(self.C) - 1

    def _add(self, d, key, v):
        d[key] = d.get(key, 0.0) + v

    def link(self, i: int, j: int, G: float) -> None:
        if G <= 0 or i == j:
            return
        self._add(self._K, (i, i), -G)
        self._add(self._K, (j, j), -G)
        self._add(self._K, (i, j), G)
        self._add(self._K, (j, i), G)

    def bound(self, i: int, inp: str, G: float, tag: str = "other") -> None:
        if G <= 0:
            return
        self._add(self._K, (i, i), -G)
        self._add(self._L, (i, self.k[inp]), G)
        self.tags.setdefault(tag, []).append((i, inp, G))

    def gain(self, i: int, inp: str, f: float = 1.0) -> None:
        self._add(self._L, (i, self.k[inp]), f)

    def term(self, i: int, j: int | None = None, inp: str | None = None, coeff: float = 0.0) -> None:
        """Add coeff * T_j (or coeff * u[inp]) to the heat flow into node i."""
        if j is not None:
            self._add(self._K, (i, j), coeff)
        else:
            self._add(self._L, (i, self.k[inp]), coeff)

    def matrices(self):
        n, m = len(self.C), len(self.inputs)
        K = np.zeros((n, n))
        L = np.zeros((n, m))
        for (i, j), v in self._K.items():
            K[i, j] += v
        for (i, j), v in self._L.items():
            L[i, j] += v
        return np.array(self.C), K, L


@dataclass
class Reduced:
    """x' = A x + B u for the nodes with mass; T_full = S x + R u."""

    A: np.ndarray
    B: np.ndarray
    S: np.ndarray
    R: np.ndarray
    dyn: np.ndarray
    C: np.ndarray  # capacities of the dynamic nodes


def reduce(C, K, L) -> Reduced:
    dyn = np.flatnonzero(C > 0)
    sta = np.flatnonzero(C <= 0)
    Kdd, Kds = K[np.ix_(dyn, dyn)], K[np.ix_(dyn, sta)]
    Ksd, Kss = K[np.ix_(sta, dyn)], K[np.ix_(sta, sta)]
    n = len(C)
    S = np.zeros((n, len(dyn)))
    R = np.zeros((n, L.shape[1]))
    S[dyn, np.arange(len(dyn))] = 1.0
    if len(sta):
        P = -np.linalg.solve(Kss, Ksd)
        Q = -np.linalg.solve(Kss, L[sta])
        Kr = Kdd + Kds @ P
        Lr = L[dyn] + Kds @ Q
        S[sta] = P
        R[sta] = Q
    else:
        Kr, Lr = Kdd, L[dyn]
    c = C[dyn]
    return Reduced(Kr / c[:, None], Lr / c[:, None], S, R, dyn, c)


def discretize(A, B, dt):
    """Exact zero-order-hold discretisation: (Phi, Gam)."""
    n, m = B.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n] = A * dt
    M[:n, n:] = B * dt
    E = expm(M)
    return E[:n, :n], E[:n, n:]


# ---------------------------------------------------------------- building
@dataclass
class CircuitInfo:
    id: str
    label: str
    zones: list
    area: float
    length: float  # in the floor [m]
    feed: float  # supply and return lines to the manifold [m]
    flow_lpm: float
    water_volume: float  # [l], floor part and feed
    velocity: float  # [m/s]
    reynolds: float
    h_inside: float  # [W/(m2 K)]
    UA: float  # whole circuit [W/K]
    NTU: float
    segments: list = field(default_factory=list)  # (zone, area, UA, eps)


class Building:
    """The house as a linear RC network. See the module docstring."""

    def __init__(self, spec: dict, params: dict | None = None):
        self.spec = spec
        p = dict(DEFAULT_PARAMS)
        for k, v in (spec.get("params") or {}).items():
            p[k] = v["value"] if isinstance(v, dict) and "value" in v else v
        p.update(params or {})
        self.p = p
        self.zones = [z["id"] for z in spec["zones"]]
        self.zone = {z["id"]: z for z in spec["zones"]}
        self.boundaries = [b["id"] for b in spec["boundaries"]]
        self.spec_boundaries = {b["id"]: b for b in spec["boundaries"]}
        self.materials = dict(MATERIALS)
        for name, m in (spec.get("materials") or {}).items():  # {"name": {"k":, "rho":, "c":}}
            self.materials[name] = Material(name, float(m["k"]), float(m["rho"]), float(m["c"]))
        self.gains = [g["id"] for g in spec.get("gains", [])]
        self.inputs = list(self.boundaries) + ["supply", "supply_rad"] + list(self.gains)
        self.circuits = self._circuit_info()
        self.radiators = self._radiator_info()
        self._models = {}
        self._disc = {}

    @property
    def on(self) -> dict:
        """The model with the circuits running (assembled when first needed)."""
        if True not in self._models:
            self._models[True] = self._model(heating=True)
        return self._models[True]

    @property
    def off(self) -> dict:
        if False not in self._models:
            self._models[False] = self._model(heating=False)
        return self._models[False]

    # ------------------------------------------------------------ helpers
    def v(self, x):
        """Resolve "$name" references to parameters."""
        if isinstance(x, str) and x.startswith("$"):
            return self.p[x[1:]]
        return x

    def layers(self, items) -> list:
        """Layers from [[material, thickness], ...]; ["R", value] is a pure resistance;
        a string names a covering preset."""
        items = self.v(items)
        if items is None:
            return []
        if isinstance(items, str):
            return list(COVERINGS[items])
        out = []
        for it in items:
            it = self.v(it)
            if isinstance(it, str):
                out.extend(COVERINGS[self.v(it)])
                continue
            name, t = self.v(it[0]), float(self.v(it[1]))
            if t <= 0:
                continue
            if name == "R":
                out.append(Layer(Material("resistance", 1.0, 0.0, 0.0), t))
            else:
                out.append(Layer(_mat(name, self.p, self.materials), t, int(it[2]) if len(it) > 2 else None))
        return out

    def _chain(self, net, layers, area, prefix, state_a=True, state_b=False):
        """RC chain of layers; returns (nodes, R before the first, R after the last) in K/W."""
        f = float(self.p["state_factor"])
        layers = [l if l.n_states else Layer(l.material, l.thickness, n_states(l.material, l.thickness, f) or None)
                  for l in layers]
        st = stack(layers, area, state_a=state_a, state_b=state_b)
        nodes = [net.node(f"{prefix}.{i}", c) for i, c in enumerate(st.capacities)]
        for i in range(len(nodes) - 1):
            net.link(nodes[i], nodes[i + 1], 1.0 / st.resistances[i + 1])
        return nodes, st.resistances[0], st.resistances[-1]

    def _surface(self, net, node, zone, area, h_c):
        net.link(node, self._air[zone], h_c * area)
        net.link(node, self._star[zone], H_RAD * area)

    def boundary_kind(self, b: str) -> str:
        """"outdoor" or "tempered"."""
        return self.spec_boundaries[b].get("kind", "outdoor" if b == "outdoor" else "tempered")

    def door_open(self, d: dict) -> bool:
        if d.get("always_open"):
            return True
        return bool((self.p.get("doors") or {}).get(d.get("id"), self.p["doors_open"]))

    def _r_out(self, to, item):
        if "R_out" in item:
            return float(self.v(item["R_out"]))
        return float(next(b for b in self.spec["boundaries"] if b["id"] == to).get("R_s", 0.0))

    def _merged_walls(self) -> list:
        """Walls with the same zones, boundary and construction joined into one (no sun in the model)."""
        out = {}
        for w in self.spec.get("walls", []):
            area = float(self.v(w["area"])) - float(self.v(w.get("area_minus", 0.0)))
            key = (w["zone"], w.get("other"), w.get("to"), w["construction"], w.get("position", "wall"),
                   float(self.v(w["R_out"])) if "R_out" in w else None)
            if key in out:
                out[key]["area"] += area
            else:
                out[key] = {**w, "area": area}
        return list(out.values())

    def envelope_area(self) -> dict:
        """Area of each zone's envelope towards outdoor boundaries (walls, roofs, windows) [m2]."""
        out = {}
        for w in self._merged_walls():
            if "to" in w and self.boundary_kind(w["to"]) == "outdoor" and w["area"] > 0:
                out[w["zone"]] = out.get(w["zone"], 0.0) + w["area"]
        for o in self.spec.get("windows", []):
            if self.boundary_kind(o.get("to", "outdoor")) == "outdoor":
                out[o["zone"]] = out.get(o["zone"], 0.0) + max(float(self.v(o["area"])), 0.0)
        return out

    def design_heat_loss(self, T_e: float = -15.0, T_int=20.0, T: dict | None = None) -> dict:
        """Design heat load of each zone (EN 12831, simplified) [W], by kind.

        Every element to a boundary loses U A (T_int - T_b), with the constant surface
        resistances of the model (EN ISO 6946); the outdoor envelope adds the thermal-bridge
        surcharge dU_tb ("thermal_bridge"); the air change n V rho c (T_int - T_e)
        ("ventilation"). Outdoor boundaries are at T_e, the others at T[b] or their default.
        T_int is one temperature or {zone: temperature}; rooms at different temperatures
        also exchange heat through internal walls, ceilings, doorways and air links ("rooms").
        Returns {zone: {kind: W}}."""
        p, spec = self.p, self.spec
        T = dict(T or {})
        Tb = {}
        for b in self.boundaries:
            if self.boundary_kind(b) == "outdoor":
                Tb[b] = float(T_e)
            else:
                Tb[b] = float(T[b]) if b in T else float(self.spec_boundaries[b].get("default", T_e))
        Ti = {z: float(T_int[z] if isinstance(T_int, dict) else T_int) for z in self.zones}
        out = {z: {} for z in self.zones}

        def add(z, tag, q):
            out[z][tag] = out[z].get(tag, 0.0) + q

        def between(a, b, G):
            if G > 0 and Ti[a] != Ti[b]:
                add(a, "rooms", G * (Ti[a] - Ti[b]))
                add(b, "rooms", G * (Ti[b] - Ti[a]))

        r_si = {"wall": 1.0 / (H_WALL + H_RAD), "roof": 1.0 / (H_UP + H_RAD), "ceiling": 1.0 / (H_UP + H_RAD),
                "floor": 1.0 / (H_DOWN + H_RAD)}
        for w in self._merged_walls():
            if w["area"] <= 0:
                continue
            pos = w.get("position", "wall")
            r = sum(l.R for l in self.layers(spec["constructions"][w["construction"]]))
            if "other" in w:
                between(w["zone"], w["other"], w["area"] / (2 * r_si[pos] + r))
            else:
                to = w["to"]
                U = 1.0 / (r_si[pos] + r + self._r_out(to, w))
                add(w["zone"], w.get("tag", w["construction"]), U * w["area"] * (Ti[w["zone"]] - Tb[to]))
        for o in spec.get("windows", []):
            area, U = float(self.v(o["area"])), float(self.v(o.get("U", 1.0)))
            if area > 0 and U > 0:
                to = o.get("to", "outdoor")
                add(o["zone"], "door" if o.get("kind") == "door" else "window", U * area * (Ti[o["zone"]] - Tb[to]))
        for fl in spec.get("floors", []):
            area = float(self.v(fl["area"]))
            above, below = self.floor_layers(fl)
            r = sum(l.R for l in above + below)
            to = fl["to"]
            if isinstance(to, dict):
                tot = sum(to.values())
                for z2, frac in to.items():
                    between(fl["zone"], z2, area * frac / tot / (r_si["floor"] + r + r_si["ceiling"]))
            else:
                U = 1.0 / (r_si["floor"] + r + self._r_out(to, fl))
                add(fl["zone"], f"floor_{to}", U * area * (Ti[fl["zone"]] - Tb[to]))
        dU = float(p["dU_tb"])
        if dU > 0:
            for z, a in self.envelope_area().items():
                add(z, "thermal_bridge", dU * a * (Ti[z] - float(T_e)))
        to_v = spec.get("ventilation_to", "outdoor")
        for z in self.zones:
            add(z, "ventilation", RHO_C_AIR * float(p["air_change"]) * float(self.zone[z]["volume"]) / 3600.0
                * (Ti[z] - Tb[to_v]))
        for d in spec.get("openings", []):
            W, H = float(d["width"]), float(d["height"])
            G = door_conductance(W, H, float(p["dT_door"])) if self.door_open(d) else float(p["door_U"]) * W * H
            between(d["a"], d["b"], G)
        for l in spec.get("air_links", []):
            between(l["a"], l["b"], float(self.v(l["G"])))
        return out

    # ------------------------------------------------------------ pipes
    def pipe_geometry(self):
        d_o = float(self.p["pipe_d"])
        d_i = d_o - 2 * float(self.p["pipe_wall"])
        return d_o, d_i

    def floor_layers(self, fl):
        """(layers above the pipe plane, layers below it) for a floor entry."""
        d_o, _ = self.pipe_geometry()
        t = float(self.v(fl.get("screed_thickness", "$screed_thickness")))
        t_above = min(t, float(self.p["pipe_cover"]) + d_o / 2)
        scr = _mat("screed", self.p, self.materials)
        above = self.layers(fl.get("covering"))
        below = []
        if t_above > 1e-3:
            above.append(Layer(scr, t_above))
        if t - t_above > 1e-3:
            below.append(Layer(scr, t - t_above))
        ins = fl.get("insulation")
        if ins:
            below += self.layers([ins])
        below += self.layers(fl.get("below"))
        if not above or not above[-1].massive:  # no screed: the "pipe plane" node is the middle of the next layer
            first = below.pop(0)
            above.append(Layer(first.material, first.thickness / 2))
            below.insert(0, Layer(first.material, first.thickness / 2))
        return above, below

    def R_x(self, fl) -> float:
        """Fictitious pipe-plane resistance of a floor [m2 K/W]."""
        d_o, _ = self.pipe_geometry()
        above, below = self.floor_layers(fl)
        k = above[-1].material.k
        # the layer under the pipes: screed below the pipes plus the insulation
        r, d = 0.0, 0.0
        for lay in below[:2]:
            r += lay.R
            d += lay.thickness
            if lay.material.k < 0.1:
                break
        if r <= 0:
            r, d = 1.0, 0.05
        return fictitious_resistance(float(self.p["spacing"]), d_o, k, d / r, d)

    def _circuit_info(self) -> list:
        p = self.p
        d_o, d_i = self.pipe_geometry()
        sp = float(p["spacing"])
        floors = {f["zone"]: f for f in self.spec.get("floors", [])}
        out = []
        for c in self.spec.get("circuits", []):
            lpm = float((p.get("flows") or {}).get(c["id"], p["flow_lpm"]))
            m = lpm / 60.0 * p["rho_water"] / 1000.0
            area = sum(float(s["area"]) for s in c["segments"])
            length = area / sp
            feed = float(c.get("feed", 0.0))
            vol = math.pi * d_i**2 / 4 * (length + feed) * 1000.0
            vel = m / p["rho_water"] / (math.pi * d_i**2 / 4) if m > 0 else 0.0
            re = 4 * m / (math.pi * d_i * p["mu_water"]) if m > 0 else 0.0
            pr = p["cp_water"] * p["mu_water"] / p["k_water"]
            h_i = pipe_nusselt(re, pr, d_i / max(length + feed, 1e-6)) * p["k_water"] / d_i
            W = m * p["cp_water"]
            segs, ua_tot = [], 0.0
            for s in c["segments"]:
                a = float(s["area"])
                L = a / sp
                r = (1.0 / (h_i * math.pi * d_i * L) + math.log(d_o / d_i) / (2 * math.pi * p["pipe_k"] * L)
                     + self.R_x(floors[s["zone"]]) / a)
                ua = 1.0 / r
                ua_tot += ua
                eps = 1.0 - math.exp(-ua / W) if W > 0 else 0.0
                segs.append((s["zone"], a, ua, eps))
            out.append(CircuitInfo(c["id"], c.get("label", c["id"]), [s["zone"] for s in c["segments"]], area,
                                   length, feed, lpm, vol, vel, re, h_i, ua_tot, ua_tot / W if W > 0 else float("inf"), segs))
        return out

    def _radiator_info(self) -> list:
        """Radiators with UA from the EN 442 curve linearised at rad_T_lin, the room at 20 degC."""
        p = self.p
        W = float(p["rad_flow_lpm"]) / 60.0 * p["rho_water"] / 1000.0 * p["cp_water"]
        dT = max(float(p["rad_T_lin"]) - 20.0, 1.0)
        out = []
        for r in self.spec.get("radiators", []):
            Qn, n = float(r["Q_n"]), float(r["n"])
            k = Qn / DT_LM_NOMINAL**n
            ua, eps = k * dT**n / dT, 0.0  # start from dT_ln = dT
            for _ in range(50):
                eps = 1.0 - math.exp(-ua / W) if W > 0 else 0.0
                q = W * eps * dT
                dtl = q / ua if q > 0 else dT
                ua_new = k * dtl ** (n - 1.0)
                if abs(ua_new - ua) < 1e-9 * ua:
                    break
                ua = ua_new
            eps = 1.0 - math.exp(-ua / W) if W > 0 else 0.0
            out.append({"id": r["id"], "zone": r["zone"], "label": r.get("label", r["id"]), "Q_n": Qn, "n": n,
                        "convective": float(r.get("convective", 0.65)), "W": W, "UA": ua, "eps": eps,
                        "Q_lin": W * eps * dT})
        return out

    # ------------------------------------------------------------ assembly
    def _model(self, heating: bool):
        p, spec = self.p, self.spec
        net = Network(self.inputs)
        self._air, self._star = {}, {}
        outputs = {}  # name -> {node: weight} or ("expr", rowdict)
        for z in spec["zones"]:
            zid = z["id"]
            V = float(z["volume"])
            self._air[zid] = net.node(f"{zid}.air", RHO_C_AIR * V * float(p["air_factor"]))
            self._star[zid] = net.node(f"{zid}.rad", 0.0)
            net.bound(self._air[zid], spec.get("ventilation_to", "outdoor"), RHO_C_AIR * float(p["air_change"]) * V / 3600.0,
                      "ventilation")
        wall_surf = {z: [] for z in self.zones}  # (node, area, kind)
        ceil_surf = {z: [] for z in self.zones}
        # walls, roofs and internal walls
        for n_w, w in enumerate(self._merged_walls()):
            area = w["area"]
            if area <= 0:
                continue
            zid = w["zone"]
            pos = w.get("position", "wall")
            h_c = {"wall": H_WALL, "roof": H_UP, "ceiling": H_UP}[pos]
            lay = self.layers(spec["constructions"][w["construction"]])
            if "other" in w:
                nodes, _, _ = self._chain(net, lay, area, f"w{n_w}", True, True)
                self._surface(net, nodes[0], zid, area, h_c)
                self._surface(net, nodes[-1], w["other"], area, h_c)
                wall_surf[zid].append((nodes[0], area, "int"))
                wall_surf[w["other"]].append((nodes[-1], area, "int"))
            else:
                to = w["to"]
                nodes, _, r_end = self._chain(net, lay, area, f"w{n_w}", True, False)
                self._surface(net, nodes[0], zid, area, h_c)
                net.bound(nodes[-1], to, 1.0 / (r_end + self._r_out(to, w) / area), w.get("tag", w["construction"]))
                kind = "out" if self.boundary_kind(to) == "outdoor" else "temp"
                (ceil_surf if pos == "roof" else wall_surf)[zid].append((nodes[0], area, kind if pos == "wall" else pos))
        # windows and external doors (massless)
        for n_o, o in enumerate(spec.get("windows", [])):
            area = float(self.v(o["area"]))
            U = float(self.v(o.get("U", 1.0)))
            if area <= 0 or U <= 0:
                continue
            zid = o["zone"]
            s = net.node(f"o{n_o}", 0.0)
            self._surface(net, s, zid, area, H_WALL)
            net.bound(s, o.get("to", "outdoor"), area / max(1.0 / U - R_SI, 1e-3), "door" if o.get("kind") == "door" else "window")
        # thermal bridges: a surcharge on the outdoor envelope, from the room air
        if float(p["dU_tb"]) > 0:
            for zid, a_env in self.envelope_area().items():
                net.bound(self._air[zid], "outdoor", float(p["dU_tb"]) * a_env, "thermal_bridge")
        # doorways between zones
        for d in spec.get("openings", []):
            a, b = self._air[d["a"]], self._air[d["b"]]
            W, H = float(d["width"]), float(d["height"])
            if self.door_open(d):
                net.link(a, b, door_conductance(W, H, float(p["dT_door"])))
            else:
                net.link(a, b, float(p["door_U"]) * W * H)
        for l in spec.get("air_links", []):
            net.link(self._air[l["a"]], self._air[l["b"]], float(self.v(l["G"])))
        # floors; with strips > 1 (meander) each circuit segment gets its own strips of floor in series
        heated = {s["zone"] for c in spec.get("circuits", []) for s in c["segments"]}
        strips = max(1, int(p["strips"]))
        seg_by_zone = {}
        for c in self.circuits:
            for si, sg in enumerate(c.segments):
                seg_by_zone.setdefault(sg[0], []).append((c.id, si, sg[1]))
        pp_of = {}  # (circuit, segment) -> pipe-plane nodes in flow order
        floor_top, floor_pp = {}, {}
        for n_f, fl in enumerate(spec.get("floors", [])):
            zid = fl["zone"]
            area = float(self.v(fl["area"]))
            parts = []  # (area, key): key None = no pipes, "all" = every segment of the zone
            if strips > 1 and zid in seg_by_zone:
                used = 0.0
                for cid, si, a_s in seg_by_zone[zid]:
                    parts += [(a_s / strips, (cid, si))] * strips
                    used += a_s
                if area - used > 0.01:
                    parts.append((area - used, None))
            else:
                parts.append((area, "all"))
            above, below = self.floor_layers(fl)
            h_c = float(p["h_floor"]) if (heating and zid in heated) else H_DOWN
            to = fl["to"]
            for n_p, (a_p, key) in enumerate(parts):
                tag = f"f{n_f}.{n_p}"
                top, _, _ = self._chain(net, above, a_p, tag + "a", True, True)
                self._surface(net, top[0], zid, a_p, h_c)
                pp = top[-1]
                floor_top.setdefault(zid, []).append((top[0], a_p, "floor"))
                floor_pp.setdefault(zid, []).append((pp, a_p, "floor"))
                if key == "all":
                    for cid, si, _ in seg_by_zone.get(zid, []):
                        pp_of[(cid, si)] = [pp]
                elif key is not None:
                    pp_of.setdefault(key, []).append(pp)
                if isinstance(to, dict):  # a ceiling of the zones below
                    nodes, r0, _ = self._chain(net, below, a_p, tag + "b", False, True)
                    net.link(pp, nodes[0], 1.0 / r0)
                    tot = sum(to.values())
                    for z2, frac in to.items():
                        self._surface(net, nodes[-1], z2, a_p * frac / tot, H_WALL)
                        ceil_surf[z2].append((nodes[-1], a_p * frac / tot, "ceiling"))
                else:
                    nodes, r0, r_end = self._chain(net, below, a_p, tag + "b", False, False)
                    net.link(pp, nodes[0], 1.0 / r0)
                    net.bound(nodes[-1], to, 1.0 / (r_end + self._r_out(to, fl) / a_p), f"floor_{to}")
        # floor-heating circuits: water through the segments (and strips) in series
        circ_rows = {}
        for c in self.circuits:
            W = c.flow_lpm / 60.0 * p["rho_water"] / 1000.0 * p["cp_water"]
            q_row = {}  # contributions to the circuit heat: ("x", node) or ("u", input)
            t_in = {("u", "supply"): 1.0}
            for si, (zid, a, ua, eps) in enumerate(c.segments):
                nodes = pp_of[(c.id, si)]
                if not (heating and W > 0):
                    continue
                for node in nodes:
                    e = eps if len(nodes) == 1 else 1.0 - math.exp(-ua / len(nodes) / W)
                    g = W * e
                    for (kind, ref), coef in t_in.items():
                        if kind == "x":
                            net.term(node, j=ref, coeff=g * coef)
                        else:
                            net.term(node, inp=ref, coeff=g * coef)
                        q_row[(kind, ref)] = q_row.get((kind, ref), 0.0) + g * coef
                    net.term(node, j=node, coeff=-g)
                    q_row[("x", node)] = q_row.get(("x", node), 0.0) - g
                    t_in = {k: (1 - e) * v for k, v in t_in.items()}
                    t_in[("x", node)] = t_in.get(("x", node), 0.0) + e
            circ_rows[c.id] = (q_row, t_in if (heating and W > 0) else None)
        # radiators: Q = g (T_in - c T_air - (1 - c) T_star), shared c : 1 - c between air and star
        rad_rows = {}
        for r in self.radiators:
            g, c = r["W"] * r["eps"], r["convective"]
            if not (heating and g > 0) or r["zone"] not in self._air:
                rad_rows[r["id"]] = None
                continue
            a, st = self._air[r["zone"]], self._star[r["zone"]]
            for node, f in ((a, c), (st, 1.0 - c)):
                net.term(node, inp="supply_rad", coeff=f * g)
                net.term(node, j=a, coeff=-f * g * c)
                net.term(node, j=st, coeff=-f * g * (1.0 - c))
            rad_rows[r["id"]] = (g, c, r["eps"], a, st)
        # heat gains
        for g in spec.get("gains", []):
            zid = self.v(g["zone"])
            if zid in self._air:
                conv = float(g.get("convective", 0.5))
                net.gain(self._air[zid], g["id"], conv)
                net.gain(self._star[zid], g["id"], 1.0 - conv)
        C, K, L = net.matrices()
        red = reduce(C, K, L)
        n_full, m = len(C), len(self.inputs)

        # outputs as rows over full nodes (Ey) and inputs (Fy)
        names, rows = [], []

        def add(name, weights: dict, inputs: dict | None = None):
            ey = np.zeros(n_full)
            fy = np.zeros(m)
            for node, wgt in weights.items():
                ey[node] += wgt
            for inp, wgt in (inputs or {}).items():
                fy[self.inputs.index(inp)] += wgt
            names.append(name)
            rows.append((ey, fy))

        def mean(items):
            tot = sum(a for _, a, _ in items)
            return {n: a / tot for n, a, _ in items} if tot > 0 else {}

        for zid in self.zones:
            add(f"{zid}.air", {self._air[zid]: 1.0})
            add(f"{zid}.rad", {self._star[zid]: 1.0})
            add(f"{zid}.op", {self._air[zid]: 0.5, self._star[zid]: 0.5})
            if zid in floor_top:
                add(f"{zid}.floor", mean(floor_top[zid]))
                add(f"{zid}.pipe_plane", mean(floor_pp[zid]))
            by_kind = {k: [s for s in wall_surf[zid] if s[2] == k] for k in ("out", "temp", "int")}
            for k, items in by_kind.items():
                if items:
                    add(f"{zid}.wall_{k}", mean(items))
            main = by_kind["out"] or by_kind["temp"] or by_kind["int"]
            if main:
                add(f"{zid}.wall", mean(main))
            if ceil_surf[zid]:
                add(f"{zid}.ceiling", mean(ceil_surf[zid]))
        total_q = {}
        total_u = {}
        for cid, (q_row, t_out) in circ_rows.items():
            wq = {ref: v for (kind, ref), v in q_row.items() if kind == "x"}
            uq = {ref: v for (kind, ref), v in q_row.items() if kind == "u"}
            add(f"{cid}.Q", wq, uq)
            for k_, v_ in wq.items():
                total_q[k_] = total_q.get(k_, 0.0) + v_
            for k_, v_ in uq.items():
                total_u[k_] = total_u.get(k_, 0.0) + v_
            if t_out is not None:
                add(f"{cid}.T_return", {ref: v for (kind, ref), v in t_out.items() if kind == "x"},
                    {ref: v for (kind, ref), v in t_out.items() if kind == "u"})
            else:
                add(f"{cid}.T_return", {}, {})
        add("Q_floor", total_q, total_u)
        rq, ru = {}, {}
        for rid, row in rad_rows.items():
            if row is None:
                add(f"{rid}.Q", {}, {})
                add(f"{rid}.T_return", {}, {})
                continue
            g, c, e, a, st = row
            wq = {a: -g * c, st: -g * (1.0 - c)}
            add(f"{rid}.Q", wq, {"supply_rad": g})
            add(f"{rid}.T_return", {a: e * c, st: e * (1.0 - c)}, {"supply_rad": 1.0 - e})
            for k_, v_ in wq.items():
                rq[k_] = rq.get(k_, 0.0) + v_
            ru["supply_rad"] = ru.get("supply_rad", 0.0) + g
        add("Q_rad", rq, ru)
        for tag, items in sorted(net.tags.items()):  # heat lost to the boundaries, by kind
            wq, uq = {}, {}
            for node, inp, G in items:
                wq[node] = wq.get(node, 0.0) + G
                uq[inp] = uq.get(inp, 0.0) - G
            add(f"loss.{tag}", wq, uq)
        Ey = np.array([r[0] for r in rows])
        Fy = np.array([r[1] for r in rows])
        Cy = Ey @ red.S
        Dy = Ey @ red.R + Fy
        return {"red": red, "names": names, "Cy": Cy, "Dy": Dy, "n": len(red.dyn), "n_full": n_full,
                "air": np.array([list(red.dyn).index(self._air[z]) for z in self.zones]),
                "net_names": [net.names[i] for i in red.dyn]}

    # ------------------------------------------------------------ results
    @property
    def n_states(self) -> int:
        return self.on["n"]

    @property
    def output_names(self) -> list:
        return self.on["names"]

    def u(self, T: dict, supply: float = 0.0, gains: dict | None = None, supply_rad: float | None = None) -> np.ndarray:
        """Input vector from boundary temperatures, supply temperatures and gains.
        A boundary missing from T takes the spec's "default" temperature; the
        radiators get the floor supply unless supply_rad is given."""
        u = np.zeros(len(self.inputs))
        for i, b in enumerate(self.boundaries):
            if b in T:
                u[i] = float(T[b])
            elif "default" in self.spec_boundaries[b]:
                u[i] = float(self.spec_boundaries[b]["default"])
            else:
                raise KeyError(f"no temperature for boundary {b!r}")
        nb = len(self.boundaries)
        u[nb] = supply
        u[nb + 1] = supply if supply_rad is None else supply_rad
        for j, g in enumerate(self.gains):
            u[nb + 2 + j] = float((gains or {}).get(g, 0.0))
        return u

    def steady(self, u, heating: bool = True) -> np.ndarray:
        """Steady state x of the dynamic nodes for constant inputs."""
        red = (self.on if heating else self.off)["red"]
        return np.linalg.solve(red.A, -red.B @ u)

    def steady_air(self, u, T_air, heating: bool = False):
        """Steady state with every zone's air held at T_air (scalar or per zone).
        Returns (x, Q) with Q the heat each zone's air needs [W]."""
        mdl = self.on if heating else self.off
        red = mdl["red"]
        ia = mdl["air"]
        n = red.A.shape[0]
        ir = np.setdiff1d(np.arange(n), ia)
        xa = np.broadcast_to(np.asarray(T_air, dtype=float), (len(ia),)).copy()
        rhs = red.B @ u
        xr = np.linalg.solve(red.A[np.ix_(ir, ir)], -(red.A[np.ix_(ir, ia)] @ xa + rhs[ir]))
        x = np.zeros(n)
        x[ia], x[ir] = xa, xr
        Q = -red.C[ia] * (red.A[ia] @ x + rhs[ia])
        return x, Q

    def outputs(self, x, u, heating: bool = True) -> np.ndarray:
        mdl = self.on if heating else self.off
        return mdl["Cy"] @ x + mdl["Dy"] @ u

    def discretized(self, dt: float, heating: bool):
        key = (float(dt), bool(heating))
        if key not in self._disc:
            red = (self.on if heating else self.off)["red"]
            self._disc[key] = discretize(red.A, red.B, dt)
        return self._disc[key]

    def simulate(self, days: float, dt: float, T: dict, T_init: float, t_on_h: float = 0.0,
                 t_off_h: float | None = None, supply=(35.0, 0.0, 35.0), gains: dict | None = None,
                 T_out_amp: float = 0.0, init: str = "steady", out_boundary: str = "outdoor",
                 rad_supply: float | None = None) -> dict:
        """Run a scenario. T: boundary temperatures; supply: (start, rise per day, max) [degC]
        for the floor circuits; the radiators get the same, or rad_supply when given;
        the heating runs from t_on_h to t_off_h hours; the outdoor temperature swings by
        +-T_out_amp a day (lowest at 5 am, the run starting at midnight)."""
        steps = int(round(days * 86400.0 / dt))
        T = dict(T)
        u0 = self.u(T, 0.0, {})
        if init == "uniform":
            x = np.full(self.off["n"], float(T_init))
        else:
            x, _ = self.steady_air(u0, T_init, heating=False)
        Y = np.zeros((steps + 1, len(self.on["names"])))
        t = np.arange(steps + 1) * dt
        T_base = float(T[out_boundary])
        T_s0, rate, T_max = (float(v) for v in supply)
        heat = np.zeros(steps + 1, dtype=bool)
        U = np.zeros((steps + 1, len(self.inputs)))

        def inputs_at(tt):
            on = tt >= t_on_h * 3600.0 and (t_off_h is None or tt < t_off_h * 3600.0)
            Td = dict(T)
            Td[out_boundary] = T_base - T_out_amp * math.cos(2 * math.pi * (tt / 86400.0 - 5.0 / 24.0))
            ts = min(T_max, T_s0 + rate * max(0.0, tt - t_on_h * 3600.0) / 86400.0) if on else 0.0
            return on, self.u(Td, ts, gains, (rad_supply if on else 0.0) if rad_supply is not None else None)

        ret = np.array([n.endswith(".T_return") for n in self.on["names"]])
        for k in range(steps + 1):
            on_now, u_now = inputs_at(t[k])
            heat[k], U[k] = on_now, u_now
            Y[k] = self.outputs(x, u_now, on_now)
            if not on_now:
                Y[k, ret] = np.nan
            if k == steps:
                break
            on, u = inputs_at(t[k] + 0.5 * dt)  # inputs held over the step at their mid-step value
            Phi, Gam = self.discretized(dt, on)
            x = Phi @ x + Gam @ u
        return {"t_h": t / 3600.0, "names": self.on["names"], "Y": Y, "heating": heat, "x_end": x, "U": U}
