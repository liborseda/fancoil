"""Floor heating loops on top of the generic parcel exchanger.

Physics
-------
One heating circuit: a pipe of length L laid in a screed at a spacing T,
serving a floor area A (L = A / T unless given). The water moves along the
pipe as parcels; the pipe is cut into M cells, each the floor area A / M
around its piece of pipe. Every cell holds the same layered floor, as an RC
network:

    room (air + radiant)
      |  surface heat transfer
    floor covering
    screed                      <- the pipes lie at the bottom of the screed
    ======= pipe plane =======  <- node 0, in contact with the water
    insulation
    structure below (optional)
      |  R_below
    space below (ground or another room)

Water to pipe plane: convection inside the pipe, the pipe wall and the
"fictitious" resistance between the pipe surface and the mean temperature of
the pipe plane (ISO 11855 / TRNSYS Type 56 active layer, as in
Buildings.Fluid.HeatExchangers.RadiantSlabs of the Modelica Buildings
Library). The layers are discretised as in that library
(`core.conduction`). The meander and the spiral (bifilar) layout give the
same model here: heat flow along the floor between neighbouring pipe runs is
neglected, as in the Modelica model.

Surface heat transfer, two options:

* "en1264" (default): the EN 1264 base characteristic q = 8.92 (T_F - T_i)**1.1
  W/m2 between the mean floor surface and the room, split into a convective
  part (to the room air) and a radiative part (to the mean radiant
  temperature) by `radiant_fraction`;
* "detailed": free convection q = 1.51 dT**(4/3) (heat flowing up; 0.76 when
  the floor is colder than the air) plus grey-body radiation, as in the
  Modelica examples.

In the core, the floor is one K-node network per cell and three sinks: the
room air, the mean radiant temperature, and the space below.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .core.conduction import Layer, Material, stack
from .core.exchanger import BodyNetwork, ConductanceHold, ParcelExchanger
from .core.functions import reg_nonzero_power

SIGMA = 5.670374419e-8

# ---------------------------------------------------------------- materials
# Typical values; check your products' data sheets.
MATERIALS = {
    "cement screed": Material("cement screed", k=1.2, rho=2000.0, c=1000.0),  # EN 1264 test screed
    "anhydrite screed": Material("anhydrite screed", k=1.6, rho=2100.0, c=1000.0),  # calcium sulphate, flowing
    "concrete": Material("concrete", k=2.0, rho=2400.0, c=1000.0),
    "EPS": Material("EPS", k=0.035, rho=20.0, c=1450.0),
    "XPS": Material("XPS", k=0.034, rho=35.0, c=1450.0),
    "PIR": Material("PIR", k=0.022, rho=32.0, c=1400.0),
    "mineral wool": Material("mineral wool", k=0.038, rho=150.0, c=840.0),
    "ceramic": Material("ceramic", k=1.3, rho=2300.0, c=840.0),
    "tile adhesive": Material("tile adhesive", k=0.8, rho=1500.0, c=1000.0),
    "stone": Material("stone", k=2.3, rho=2600.0, c=800.0),
    "PVC": Material("PVC", k=0.17, rho=1400.0, c=1000.0),
    "laminate": Material("laminate", k=0.17, rho=850.0, c=1700.0),
    "underlay": Material("underlay", k=0.04, rho=100.0, c=1500.0),
    "oak": Material("oak", k=0.18, rho=700.0, c=1600.0),
    "carpet": Material("carpet", k=0.06, rho=200.0, c=1300.0),
}


def _m(name: str) -> Material:
    return MATERIALS[name]


# Floor coverings as layers, top first. Resistances are given for orientation;
# EN 1264 designs for R up to 0.15 m2K/W.
COVERINGS = {
    "none": (),
    "ceramic tiles": (Layer(_m("ceramic"), 0.010), Layer(_m("tile adhesive"), 0.004)),  # R ~ 0.013
    "stone": (Layer(_m("stone"), 0.020), Layer(_m("tile adhesive"), 0.005)),  # R ~ 0.015
    "vinyl": (Layer(_m("PVC"), 0.004),),  # R ~ 0.024
    "laminate": (Layer(_m("laminate"), 0.008), Layer(_m("underlay"), 0.002)),  # R ~ 0.097
    "engineered wood": (Layer(_m("oak"), 0.014),),  # R ~ 0.078
    "carpet": (Layer(_m("carpet"), 0.008),),  # R ~ 0.13
}


@dataclass(frozen=True)
class Pipe:
    name: str
    d_out: float  # [m]
    wall: float  # [m]
    k: float  # wall conductivity [W/(m K)]
    roughness: float = 7e-6

    @property
    def d_in(self) -> float:
        return self.d_out - 2.0 * self.wall


PIPES = {
    "PE-Xa 16x2": Pipe("PE-Xa 16x2", 0.016, 0.002, 0.35),
    "PE-Xa 17x2": Pipe("PE-Xa 17x2", 0.017, 0.002, 0.35),
    "PE-Xa 18x2": Pipe("PE-Xa 18x2", 0.018, 0.002, 0.35),
    "PE-Xa 20x2": Pipe("PE-Xa 20x2", 0.020, 0.002, 0.35),
    "PE-RT 16x2": Pipe("PE-RT 16x2", 0.016, 0.002, 0.40),
    "PE-RT/Al/PE-RT 16x2": Pipe("PE-RT/Al/PE-RT 16x2", 0.016, 0.002, 0.45),
    "PE-Xa 14x2": Pipe("PE-Xa 14x2", 0.014, 0.002, 0.35),
}


def _layers(x, default_material: str | None = None) -> tuple:
    """Accept a preset name, a Layer, or a sequence of Layers."""
    if x is None:
        return ()
    if isinstance(x, str):
        return COVERINGS[x]
    if isinstance(x, Layer):
        return (x,)
    return tuple(x)


def fictitious_resistance(spacing: float, d_out: float, k: float, k_ins: float, d_ins: float) -> float:
    """Resistance between the pipe surface and the mean pipe-plane temperature [m2 K/W].

    Floor-heating formula of Buildings.Fluid.HeatExchangers.RadiantSlabs.
    BaseClasses.Functions.AverageResistance (TRNSYS 17 Type 56 active layer),
    k: conductivity of the layer that holds the pipes, k_ins and d_ins: the
    layer below it (the insulation).
    """
    alpha = k_ins / d_ins
    s = np.arange(1, 101, dtype=float)
    a = alpha / k * spacing
    inf_sum = -np.sum((a - 2 * math.pi * s) / (a + 2 * math.pi * s) * np.exp(-4 * math.pi * s * d_ins / spacing) / s)
    return spacing * (math.log(spacing / math.pi / d_out) + inf_sum) / (2 * math.pi * k)


def pipe_nusselt(re: float, pr: float, d_over_l: float = 0.0) -> float:
    """Mean Nusselt number in a straight pipe (VDI Heat Atlas): laminar with thermal
    entry, Gnielinski for turbulent flow, linear blend for 2300 < Re < 1e4."""
    re = max(re, 1e-9)

    def lam(r):
        nu1, nu2 = 3.66, 1.615 * (r * pr * d_over_l) ** (1 / 3)
        return (nu1**3 + 0.7**3 + (nu2 - 0.7) ** 3) ** (1 / 3) if nu2 > 0.7 else (nu1**3 + 0.7**3) ** (1 / 3)

    def turb(r):
        xi = (1.8 * math.log10(r) - 1.5) ** -2
        return (xi / 8) * (r - 1000) * pr / (1 + 12.7 * math.sqrt(xi / 8) * (pr ** (2 / 3) - 1)) * (1 + d_over_l ** (2 / 3))

    if re <= 2300:
        return lam(re)
    if re >= 1e4:
        return turb(re)
    g = (re - 2300) / (1e4 - 2300)
    return (1 - g) * lam(2300) + g * turb(1e4)


@dataclass(frozen=True)
class FloorSpec:
    """One floor-heating circuit.

    area             : floor area served [m2]
    spacing          : pipe spacing [m]
    pipe             : Pipe or a name from PIPES
    screed           : Material or a name from MATERIALS
    screed_thickness : total screed thickness, the pipes lying at its bottom [m]
    covering         : name from COVERINGS, or Layers (top first)
    insulation       : Material or name; insulation_thickness [m]
    below            : Layers under the insulation (top first), e.g. a concrete slab
    R_below          : resistance from the underside to the space below [m2 K/W]
    pipe_length      : None: area / spacing
    surface          : "en1264" or "detailed" (see module doc)
    radiant_fraction : radiative share of the surface heat (mode "en1264")
    emissivity       : effective emissivity floor <-> room (mode "detailed")
    below_surface    : for "detailed" only: model the underside as a ceiling of a room
                       below (free convection + radiation) instead of R_below
    """

    area: float
    spacing: float = 0.15
    pipe: Pipe | str = "PE-Xa 16x2"
    screed: Material | str = "cement screed"
    screed_thickness: float = 0.065
    covering: object = "ceramic tiles"
    insulation: Material | str = "EPS"
    insulation_thickness: float = 0.05
    below: tuple = ()
    R_below: float = 0.17
    pipe_length: float | None = None
    surface: str = "en1264"
    radiant_fraction: float = 0.5
    emissivity: float = 0.9
    below_surface: bool = False
    screed_states: int | None = None
    cp_water: float = 4180.0
    rho_water: float = 994.0
    mu_water: float = 7.2e-4  # dynamic viscosity at about 35 degC [Pa s]
    k_water: float = 0.623  # thermal conductivity [W/(m K)]
    name: str = "floor circuit"
    info: dict = field(default_factory=dict, compare=False)

    @property
    def pipe_(self) -> Pipe:
        return PIPES[self.pipe] if isinstance(self.pipe, str) else self.pipe

    @property
    def screed_(self) -> Material:
        return MATERIALS[self.screed] if isinstance(self.screed, str) else self.screed

    @property
    def insulation_(self) -> Material:
        return MATERIALS[self.insulation] if isinstance(self.insulation, str) else self.insulation

    @property
    def length(self) -> float:
        return self.pipe_length if self.pipe_length is not None else self.area / self.spacing

    @property
    def water_mass(self) -> float:
        d = self.pipe_.d_in
        return self.rho_water * math.pi * d * d / 4 * self.length

    def layers_above(self) -> tuple:
        """Covering and screed, from the floor surface down to the pipe plane."""
        return _layers(self.covering) + (Layer(self.screed_, self.screed_thickness, self.screed_states),)

    def layers_below(self) -> tuple:
        """Insulation and structure, from the pipe plane down."""
        return (Layer(self.insulation_, self.insulation_thickness),) + _layers(self.below)

    @property
    def R_x(self) -> float:
        """Fictitious pipe-plane resistance per m2 of floor [m2 K/W]."""
        return fictitious_resistance(self.spacing, self.pipe_.d_out, self.screed_.k, self.insulation_.k, self.insulation_thickness)

    def h_inside(self, m_w: float) -> float:
        """Convective coefficient inside the pipe [W/(m2 K)]."""
        d = self.pipe_.d_in
        re = 4 * m_w / (math.pi * d * self.mu_water)
        pr = self.cp_water * self.mu_water / self.k_water
        return pipe_nusselt(re, pr, d / self.length) * self.k_water / d

    def UA_wb(self, m_w: float) -> float:
        """Water to pipe-plane conductance of the whole circuit [W/K]."""
        p = self.pipe_
        L = self.length
        r_conv = 1.0 / (self.h_inside(max(m_w, 0.0)) * math.pi * p.d_in * L)
        r_wall = math.log(p.d_out / p.d_in) / (2 * math.pi * p.k * L)
        return 1.0 / (r_conv + r_wall + self.R_x / self.area)


@dataclass
class FloorStep:
    Q: float  # heat to the room (air + radiant) [W]
    Q_conv: float
    Q_rad: float
    Q_down: float  # heat to the space below [W]
    T_return: float
    exits: list = field(default_factory=list)


@dataclass
class FloorSteady:
    Q: float
    Q_conv: float
    Q_rad: float
    Q_down: float
    T_return: float
    T_surface: np.ndarray
    g: np.ndarray
    iterations: int


class FloorLoop(ParcelExchanger):
    """A floor-heating circuit. Sinks: 0 room air, 1 mean radiant temperature, 2 space below.

    g_rtol: the surface conductances depend on the surface temperature; they
    are re-evaluated every step but passed on unchanged until they move by
    more than g_rtol (relative), which lets propagators be reused
    (core.ConductanceHold). 0 re-evaluates them every step.
    """

    def __init__(self, spec: FloorSpec, n_parcels: int = 20, parcels_per_cell: int = 2,
                 magnus_order: int = 2, ss_correction: bool = True, delta: float = 0.05,
                 g_rtol: float = 0.001):
        self.spec = spec
        self.delta = delta
        self._hold = ConductanceHold(g_rtol)
        above = stack(spec.layers_above(), spec.area, state_a=True, state_b=True)
        below = stack(spec.layers_below(), spec.area, state_a=False, state_b=True)
        # nodes: above chain top..pipe plane, then below chain
        n_above = len(above.capacities)
        order = list(range(n_above - 1, -1, -1))  # pipe plane first
        caps = [above.capacities[i] for i in order] + list(below.capacities)
        new = {old: i for i, old in enumerate(order)}
        links = []
        for i in range(n_above - 1):  # resistances between consecutive states above
            links.append((new[i], new[i + 1], 1.0 / above.resistances[i + 1]))
        prev = 0  # the pipe plane
        for j, r in enumerate(below.resistances[:-1]):
            nxt = n_above + j
            links.append((prev, nxt, 1.0 / r))
            prev = nxt
        self.i_surface = new[0]
        self.i_bottom = len(caps) - 1
        self._r_below_extra = below.resistances[-1]  # 0: state at the underside
        self.n_above = n_above
        body = BodyNetwork(capacities=tuple(caps), links=tuple(links))
        super().__init__(
            water_mass=spec.water_mass,
            body=body,
            n_sinks=3,
            n_parcels=n_parcels,
            parcels_per_cell=parcels_per_cell,
            cp_water=spec.cp_water,
            magnus_order=magnus_order,
            ss_correction=ss_correction,
        )

    # ------------------------------------------------------------ physics
    def conductances(self, T_air: float, T_rad: float, T_below: float, T_nodes=None) -> np.ndarray:
        """Sink conductances (M, K, 3) for given node temperatures (default: the current ones)."""
        s = self.spec
        tn = self.T_nodes if T_nodes is None else np.asarray(T_nodes, dtype=float)
        ts = tn[:, self.i_surface]
        tb = tn[:, self.i_bottom]
        a = s.area / self.M
        g = np.zeros((self.M, self.K, 3))
        if s.surface == "en1264":
            g[:, self.i_surface, 0] = (1 - s.radiant_fraction) * 8.92 * a * reg_nonzero_power(ts - T_air, 0.1, self.delta)
            g[:, self.i_surface, 1] = s.radiant_fraction * 8.92 * a * reg_nonzero_power(ts - T_rad, 0.1, self.delta)
        elif s.surface == "detailed":
            g[:, self.i_surface, 0] = a * _free_convection(ts - T_air, up=True, delta=self.delta)
            g[:, self.i_surface, 1] = a * _radiation(ts, T_rad, s.emissivity)
        else:
            raise ValueError("surface must be 'en1264' or 'detailed'")
        if s.below_surface and s.surface == "detailed":
            g[:, self.i_bottom, 2] = a * (_free_convection(tb - T_below, up=False, delta=self.delta)
                                          + _radiation(tb, T_below, s.emissivity))
        else:
            g[:, self.i_bottom, 2] = a / (s.R_below + self._r_below_extra * s.area)
        return g

    def steady_state(self, m_w: float, T_supply: float, T_air: float, T_rad: float | None = None,
                     T_below: float | None = None, g0=None, tol: float = 1e-10, max_iter: int = 300) -> FloorSteady:
        T_rad = T_air if T_rad is None else T_rad
        T_below = T_air if T_below is None else T_below
        m_w = max(float(m_w), 0.0)
        ua = self.spec.UA_wb(m_w)
        if g0 is None:
            guess = np.full((self.M, self.K), 0.5 * (T_supply + T_air) if m_w > 0 else T_air)
            g = self.conductances(T_air, T_rad, T_below, guess)
        else:
            g = np.asarray(g0, dtype=float)
        it = 0
        for it in range(1, max_iter + 1):
            vals = self.steady(m_w, ua, g).evaluate(T_supply, [T_air, T_rad, T_below])
            g_new = self.conductances(T_air, T_rad, T_below, vals.T_body)
            mask = g > 0
            change = np.max(np.abs(g_new[mask] - g[mask]) / g[mask]) if mask.any() else 0.0
            g = g_new
            if change < tol:
                break
        vals = self.steady(m_w, ua, g).evaluate(T_supply, [T_air, T_rad, T_below])
        q = vals.Q_sinks
        return FloorSteady(float(q[0] + q[1]), float(q[0]), float(q[1]), float(q[2]),
                           vals.T_out if m_w > 0 else float("nan"), vals.T_body[:, self.i_surface], g, it)

    # ------------------------------------------------------------ running
    def reset(self, T_water=20.0, T_body=None) -> None:
        self._hold.reset()
        super().reset(T_water, T_body)

    def reset_steady(self, m_w: float, T_supply: float, T_air: float, T_rad: float | None = None,
                     T_below: float | None = None) -> FloorSteady:
        T_rad = T_air if T_rad is None else T_rad
        T_below = T_air if T_below is None else T_below
        st = self.steady_state(m_w, T_supply, T_air, T_rad, T_below)
        super().reset_steady(max(float(m_w), 0.0), T_supply, [T_air, T_rad, T_below], self.spec.UA_wb(m_w), st.g)
        return st

    def advance(self, dt: float, m_w: float, T_supply: float, T_air: float, T_rad: float | None = None,
                T_below: float | None = None) -> FloorStep:
        T_rad = T_air if T_rad is None else T_rad
        T_below = T_air if T_below is None else T_below
        m_w = max(float(m_w), 0.0)
        g, key = self._hold(self.conductances(T_air, T_rad, T_below))
        step = super().advance(dt, m_w, T_supply, [T_air, T_rad, T_below], self.spec.UA_wb(m_w), g, key)
        q = step.Q
        return FloorStep(float(q[0] + q[1]), float(q[0]), float(q[1]), float(q[2]), step.T_out, step.exits)

    @property
    def T_surface(self) -> np.ndarray:
        return self.T_nodes[:, self.i_surface]

    @property
    def T_pipe_plane(self) -> np.ndarray:
        return self.T_nodes[:, 0]

    @property
    def T_underside(self) -> np.ndarray:
        return self.T_nodes[:, self.i_bottom]


def _free_convection(dT, up: bool, delta: float):
    """Conductance per m2 of free convection at a horizontal surface, dT = surface - air.

    q = 1.51 |dT|**(4/3) when heat flows up (warm floor, or cold ceiling),
    q = 0.76 |dT|**(4/3) when it flows down (Buildings.HeatTransfer.Convection.
    Functions.HeatFlux.floor / ceiling).
    """
    dT = np.asarray(dT, dtype=float)
    heat_up = dT > 0 if up else dT < 0
    coef = np.where(heat_up, 1.51, 0.76)
    return coef * reg_nonzero_power(dT, 1.0 / 3.0, delta)


def _radiation(Ts, Tr, emissivity: float):
    """Linearised grey-body radiation conductance per m2 (exact for the given temperatures)."""
    a = np.asarray(Ts, dtype=float) + 273.15
    b = np.asarray(Tr, dtype=float) + 273.15
    return emissivity * SIGMA * (a * a + b * b) * (a + b)
