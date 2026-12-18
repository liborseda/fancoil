"""Panel radiators on top of the generic parcel exchanger.

Physics
-------
The water runs through the radiator from the inlet to the outlet; the flow
path is cut into M strips (cells). Each strip has one body node: the steel,
in contact with the water through a water-side conductance UA_wb. The steel
gives heat to the room with the EN 442 power law, applied locally and split
into a convective part (to the room air) and a radiative part (to the mean
radiant temperature of the room):

    q_conv = (1 - f_rad) k |T_b - T_air|**(n-1) (T_b - T_air)
    q_rad  =      f_rad  k |T_b - T_rad|**(n-1) (T_b - T_rad)

This is the heat-transfer law of RadiatorEN442_2 in the Modelica Buildings
Library, which discretises the water path the same way; here the water moves
as parcels (no numerical diffusion of temperature fronts) and the steel is a
state of its own. The coefficient k is calibrated so that the model gives the
catalogue output Q_N at the nominal temperatures (EN 442: 75/65/20 degC) and
the corresponding nominal flow.

In the core, the radiator is one body node per cell and two sinks: the room
air and the mean radiant temperature. The sink conductances depend on the
steel temperature; they are evaluated at the start of every step and held
over the step (optionally re-evaluated once at the middle of the step), and
passed on unchanged while they move by less than g_rtol, so that propagators
can be reused (core.ConductanceHold).

Catalogue data
--------------
`korado()` builds radiators from the Korado RADIK catalogue (all product
lines, types and heights of Korado's EN 442 output calculator; see
dev/extract_korado.py). The catalogue gives the nominal output per metre and
the exponent n. It does not give the steel mass or the water content; those
are estimated from the panel construction (`panel_estimates`) unless given.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from importlib import resources

import numpy as np

from .core.exchanger import BodyNetwork, ConductanceHold, ParcelExchanger
from .core.functions import reg_nonzero_power

DT_LM_NOMINAL = (75.0 - 65.0) / math.log((75.0 - 20.0) / (65.0 - 20.0))  # 49.83 K


# --------------------------------------------------------------- EN 442 law
def log_mean_dt(T_supply: float, T_return: float, T_air: float) -> float:
    """Logarithmic mean temperature difference of a radiator [K]."""
    a, b = T_supply - T_air, T_return - T_air
    if a <= 0 or b <= 0:
        return float("nan")
    if abs(a - b) < 1e-9 * a:
        return 0.5 * (a + b)
    return (a - b) / math.log(a / b)


def en442_output(Q_nominal: float, n: float, T_supply: float, T_return: float, T_air: float,
                 dt_nominal: float = DT_LM_NOMINAL, method: str = "en442") -> float:
    """Catalogue output for other temperatures, from the nominal output and exponent.

    method "lmtd":  Q = Q_N (dT_lm / dT_N)**n with the log-mean difference.
    method "en442": as Korado's calculator does it: the log-mean difference,
                    or the arithmetic mean difference (T_s + T_r)/2 - T_air
                    against 50 K when (T_r - T_air)/(T_s - T_air) >= 0.7.
                    (Korado's sheet tests the ratio against 20 degC instead
                    of the room temperature; here the room temperature is used.)
    """
    if method == "en442" and (T_return - T_air) / (T_supply - T_air) >= 0.7:
        dt = 0.5 * (T_supply + T_return) - T_air
        return Q_nominal * (dt / 50.0) ** n
    return Q_nominal * (log_mean_dt(T_supply, T_return, T_air) / dt_nominal) ** n


# ------------------------------------------------------------- radiator data
@dataclass(frozen=True)
class RadiatorSpec:
    """What the model needs to know about one radiator.

    Q_nominal       : output at the nominal temperatures [W]
    n               : EN 442 exponent
    water_volume    : water content [l]
    mass            : steel (dry) mass [kg]
    radiant_fraction: share of the output that is radiation (0..1)
    T_supply_nominal, T_return_nominal, T_air_nominal: nominal temperatures [degC]
    ua_wb           : water-to-steel conductance [W/K]; None: `ua_wb_ratio` times
                      the nominal linear conductance Q_N / dT_lm
    """

    name: str
    Q_nominal: float
    n: float
    water_volume: float
    mass: float
    radiant_fraction: float = 0.3
    T_supply_nominal: float = 75.0
    T_return_nominal: float = 65.0
    T_air_nominal: float = 20.0
    ua_wb: float | None = None
    ua_wb_ratio: float = 20.0
    c_steel: float = 470.0
    rho_water: float = 1000.0
    cp_water: float = 4180.0
    info: dict = field(default_factory=dict, compare=False)

    @property
    def m_nominal(self) -> float:
        """Nominal water flow [kg/s]."""
        return self.Q_nominal / (self.cp_water * (self.T_supply_nominal - self.T_return_nominal))

    @property
    def dt_nominal(self) -> float:
        return log_mean_dt(self.T_supply_nominal, self.T_return_nominal, self.T_air_nominal)

    @property
    def UA_wb(self) -> float:
        if self.ua_wb is not None:
            return float(self.ua_wb)
        return self.ua_wb_ratio * self.Q_nominal / self.dt_nominal

    @property
    def C_steel(self) -> float:
        return self.mass * self.c_steel

    @property
    def water_mass(self) -> float:
        return self.water_volume * 1e-3 * self.rho_water

    def output(self, T_supply: float, T_return: float, T_air: float, method: str = "en442") -> float:
        """Catalogue (EN 442) output at other temperatures [W]."""
        return en442_output(self.Q_nominal, self.n, T_supply, T_return, T_air, self.dt_nominal, method)


# Assumed radiant fractions of panel radiators by type. Panels without
# convector fins radiate about half of their output; every convector layer
# adds mostly convection. Typical values, not catalogue data.
RADIANT_FRACTION = {"10": 0.50, "11": 0.35, "20": 0.40, "21": 0.30, "22": 0.25, "30": 0.33, "32": 0.22, "33": 0.20}


def panel_estimates(type_code: str, height_mm: float) -> tuple[float, float]:
    """Estimated water content [l/m] and steel mass [kg/m] of a panel radiator.

    Rough construction model (replace by catalogue values when you have them):
    a panel is two 1.1 mm steel sheets of the radiator height and holds
    0.5 + 4.0 * H litres per metre of water; a convector layer is about
    5.8 * H kg/m of thin folded sheet; multi-panel radiators carry about
    1 kg/m of top grille and side covers. For a type 22/600 this gives
    5.8 l/m and 28.7 kg/m, in the range of panel radiators of that size.
    """
    panels, convectors = int(type_code[0]), int(type_code[1])
    h = height_mm / 1000.0
    water = panels * (0.5 + 4.0 * h)
    steel = panels * 2 * 1.1e-3 * 7850.0 * h + convectors * 5.8 * h + (1.0 if panels > 1 else 0.0)
    return water, steel


@lru_cache(maxsize=1)
def korado_catalogue() -> dict:
    """The Korado RADIK catalogue data shipped with the package."""
    text = resources.files("fancoil").joinpath("data/korado_radik.json").read_text(encoding="utf-8")
    return json.loads(text)


def korado_lines() -> dict[str, str]:
    """Product-line codes and names, e.g. {'50-00': 'RADIK KLASIK', '60-00': 'RADIK VK', ...}."""
    return {code: e["name"] for code, e in korado_catalogue()["lines"].items()}


def _find_line(line: str) -> str:
    lines = korado_catalogue()["lines"]
    if line in lines:
        return line
    for code, e in lines.items():
        if e["name"].lower() == line.lower():
            return code
    raise KeyError(f"unknown Korado product line {line!r}; see korado_lines()")


def korado(type_code: str | int, height: int, length: int, line: str = "RADIK VK", **overrides) -> RadiatorSpec:
    """A Korado radiator from the catalogue, e.g. korado(22, 600, 1000).

    type_code : 10, 11, 20, 21, 22, 30, 32 or 33 (panels and convector layers)
    height    : mm, as in the catalogue (200 ... 900; tall models up to 2600)
    length    : mm
    line      : product-line name or code (default RADIK VK)
    overrides : any RadiatorSpec field, e.g. water_volume=6.1, mass=29.5 from a data sheet
    """
    code = _find_line(line)
    entry = korado_catalogue()["lines"][code]
    t = str(type_code)
    h = str(int(height))
    if t not in entry["types"] or h not in entry["types"][t]:
        avail = {k: sorted(map(int, v)) for k, v in entry["types"].items()}
        raise KeyError(f"{entry['name']} has no type {t} of height {h} mm; available: {avail}")
    qn_per_m, n = entry["types"][t][h]
    L = length / 1000.0
    water_per_m, steel_per_m = panel_estimates(t, int(height))
    lengths = entry.get("lengths", {}).get(t, {}).get(h)
    spec = RadiatorSpec(
        name=f"Korado {entry['name']} {t}/{h}/{int(length)}",
        Q_nominal=qn_per_m * L,
        n=n,
        water_volume=water_per_m * L,
        mass=steel_per_m * L,
        radiant_fraction=RADIANT_FRACTION.get(t, 0.3),
        info={
            "line": code,
            "line_name": entry["name"],
            "type": t,
            "height": int(height),
            "length": int(length),
            "qn_per_m": qn_per_m,
            "catalogue_lengths": lengths,
            "estimated": ["water_volume", "mass", "radiant_fraction", "ua_wb"],
        },
    )
    if overrides:
        est = [k for k in spec.info["estimated"] if k not in overrides]
        spec = replace(spec, **overrides, info={**spec.info, "estimated": est})
    return spec


# ------------------------------------------------------------------- model
@dataclass
class RadiatorStep:
    Q: float  # mean heat output over the step [W]
    Q_conv: float  # convective part [W]
    Q_rad: float  # radiative part [W]
    T_return: float  # mean outlet water temperature [degC]
    exits: list = field(default_factory=list)


@dataclass
class RadiatorSteady:
    Q: float
    Q_conv: float
    Q_rad: float
    T_return: float
    T_body: np.ndarray  # steel temperature of every strip
    g: np.ndarray  # converged sink conductances (M, 1, 2)
    iterations: int


class Radiator(ParcelExchanger):
    """A panel radiator: water parcels through M strips of steel.

    Sinks: 0 = room air (convective part), 1 = mean radiant temperature.
    """

    def __init__(
        self,
        spec: RadiatorSpec,
        n_parcels: int = 20,
        parcels_per_cell: int = 1,
        magnus_order: int = 2,
        ss_correction: bool = True,
        corrector: bool = False,
        delta: float = 0.05,
        g_rtol: float = 0.001,
    ):
        self.spec = spec
        self.corrector = corrector
        self.delta = delta
        self._hold = ConductanceHold(g_rtol)
        super().__init__(
            water_mass=spec.water_mass,
            body=BodyNetwork.single(spec.C_steel),
            n_sinks=2,
            n_parcels=n_parcels,
            parcels_per_cell=parcels_per_cell,
            cp_water=spec.cp_water,
            magnus_order=magnus_order,
            ss_correction=ss_correction,
        )
        self.k = self._calibrate()

    # ------------------------------------------------------------ physics
    def conductances(self, T_air: float, T_rad: float | None = None, T_body=None, k: float | None = None) -> np.ndarray:
        """Sink conductances (M, 1, 2) for given steel temperatures (default: the current ones)."""
        if T_rad is None:
            T_rad = T_air
        tb = self.T_nodes[:, 0] if T_body is None else np.asarray(T_body, dtype=float)
        kc = (self.k if k is None else k) / self.M
        fr = self.spec.radiant_fraction
        n1 = self.spec.n - 1.0
        g = np.empty((self.M, 1, 2))
        g[:, 0, 0] = (1.0 - fr) * kc * reg_nonzero_power(tb - T_air, n1, self.delta)
        g[:, 0, 1] = fr * kc * reg_nonzero_power(tb - T_rad, n1, self.delta)
        return g

    def steady_state(self, m_w: float, T_supply: float, T_air: float, T_rad: float | None = None,
                     k: float | None = None, g0=None, tol: float = 1e-10, max_iter: int = 200) -> RadiatorSteady:
        """Steady state with the temperature-dependent heat transfer (fixed-point iteration)."""
        if T_rad is None:
            T_rad = T_air
        m_w = max(float(m_w), 0.0)
        ua = self.spec.UA_wb
        if g0 is None:
            tb0 = np.full(self.M, 0.5 * (T_supply + T_air) if m_w > 0 else T_air)
            g = self.conductances(T_air, T_rad, tb0, k)
        else:
            g = np.asarray(g0, dtype=float)
        it = 0
        for it in range(1, max_iter + 1):
            vals = self.steady(m_w, ua, g).evaluate(T_supply, [T_air, T_rad])
            g_new = self.conductances(T_air, T_rad, vals.T_body[:, 0], k)
            change = np.max(np.abs(g_new - g) / np.maximum(g, 1e-300))
            g = g_new
            if change < tol:
                break
        vals = self.steady(m_w, ua, g).evaluate(T_supply, [T_air, T_rad])
        qs = vals.Q_sinks
        t_ret = vals.T_out if m_w > 0 else float("nan")
        return RadiatorSteady(float(qs.sum()), float(qs[0]), float(qs[1]), t_ret, vals.T_body[:, 0], g, it)

    def _calibrate(self) -> float:
        """Coefficient k [W/K^n] that reproduces Q_N at the nominal point."""
        s = self.spec
        m = s.m_nominal
        target = s.Q_nominal
        k = s.Q_nominal / s.dt_nominal**s.n
        g = None
        log_k, log_q = [], []
        for _ in range(30):
            st = self.steady_state(m, s.T_supply_nominal, s.T_air_nominal, s.T_air_nominal, k=k, g0=g)
            g = st.g
            log_k.append(math.log(k))
            log_q.append(math.log(st.Q))
            err = log_q[-1] - math.log(target)
            if abs(err) < 1e-12:
                break
            if len(log_k) >= 2 and log_q[-1] != log_q[-2]:
                slope = (log_q[-1] - log_q[-2]) / (log_k[-1] - log_k[-2])
            else:
                slope = 1.0 / s.n
            k = math.exp(log_k[-1] - err / max(slope, 1e-3))
        return k

    # ------------------------------------------------------------ running
    def reset(self, T_water=20.0, T_body=None) -> None:
        self._hold.reset()
        super().reset(T_water, T_body)

    def reset_steady(self, m_w: float, T_supply: float, T_air: float, T_rad: float | None = None) -> RadiatorSteady:
        """Start from the steady state for constant inputs; returns it."""
        if T_rad is None:
            T_rad = T_air
        st = self.steady_state(m_w, T_supply, T_air, T_rad)
        super().reset_steady(max(float(m_w), 0.0), T_supply, [T_air, T_rad], self.spec.UA_wb, st.g)
        return st

    def advance(self, dt: float, m_w: float, T_supply: float, T_air: float, T_rad: float | None = None) -> RadiatorStep:
        """Advance by dt seconds with inputs held constant over the step."""
        if T_rad is None:
            T_rad = T_air
        ua = self.spec.UA_wb
        g = self.conductances(T_air, T_rad)
        if self.corrector:
            snap = self.snapshot()
            tb0 = self.T_nodes[:, 0]
            super().advance(dt, m_w, T_supply, [T_air, T_rad], ua, g)
            tb_mid = 0.5 * (tb0 + self.T_nodes[:, 0])
            self.restore(snap)
            g = self.conductances(T_air, T_rad, tb_mid)
        g, key = self._hold(g)
        step = super().advance(dt, m_w, T_supply, [T_air, T_rad], ua, g, key)
        q = step.Q
        return RadiatorStep(float(q.sum()), float(q[0]), float(q[1]), step.T_out, step.exits)

    @property
    def T_steel(self) -> np.ndarray:
        return self.T_nodes[:, 0]
