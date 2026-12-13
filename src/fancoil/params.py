"""Coil parameters and heat-transfer-coefficient (UA) models.

All quantities inside the package are SI: water mass flow in kg/s, air volume
flow in m3/s, temperatures in degC, heat in W. The UA models accept SI flows
and convert internally to whatever unit they were fitted in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

UAFunction = Callable[[float], float]


@dataclass(frozen=True)
class PowerLawUA:
    """UA = a * max(x, x_min)**b, with x = flow_SI * unit_scale.

    The water-side coefficient in Dostal et al. is a power law in water flow
    (kg/h), clamped to a constant below a minimum flow.
    """

    a: float
    b: float
    x_min: float = 0.0
    unit_scale: float = 1.0

    def __call__(self, flow: float) -> float:
        x = max(float(flow) * self.unit_scale, self.x_min)
        if x <= 0.0:
            return 0.0
        return self.a * x**self.b


@dataclass(frozen=True)
class PolynomialUA:
    """UA = c0 + c1*x + c2*x**2 + ..., with x = flow_SI * unit_scale, clipped at >= 0.

    The air-side coefficient in Dostal et al. is a 2nd order polynomial in air flow.
    """

    coeffs: Sequence[float]
    unit_scale: float = 1.0

    def __call__(self, flow: float) -> float:
        x = float(flow) * self.unit_scale
        ua = 0.0
        for c in reversed(tuple(self.coeffs)):
            ua = ua * x + c
        return max(ua, 0.0)


@dataclass(frozen=True)
class ExtendedAirUA:
    """Air-side UA from a fit trusted on [V_lo, V_hi], with physical extensions outside it.

    - Inside [V_lo, V_hi] the fit is used unchanged.
    - Above V_hi: UA(V_hi) * (V / V_hi)**exponent. By default the exponent is the
      chord exponent of the fit between its end points, ln(UA_hi/UA_lo) / ln(V_hi/V_lo).
    - Below V_lo, forced convection tends to the air capacity rate cv_air * V
      (at low air flow the air leaves at the body temperature, so the heat taken
      cannot exceed what the air can carry). The ratio UA / (cv_air * V) grows
      linearly from 1 at zero flow to its value at V_lo, where it meets the fit.
      If the fit at V_lo is already below the capacity rate, that ratio is kept.
    - Free convection `natural` [W/K] adds at zero air flow and fades out
      linearly by V_lo, where the fit takes over.

    Only the forced part leaves through the air outlet; see `forced_fraction`.
    """

    fit: UAFunction
    V_lo: float
    V_hi: float
    natural: float = 0.0
    cv_air: float = 1195.0
    exponent: float | None = None

    @property
    def high_exponent(self) -> float:
        if self.exponent is not None:
            return float(self.exponent)
        return float(np.log(self.fit(self.V_hi) / self.fit(self.V_lo)) / np.log(self.V_hi / self.V_lo))

    def forced(self, flow: float) -> float:
        v = max(float(flow), 0.0)
        if v > self.V_hi:
            return self.fit(self.V_hi) * (v / self.V_hi) ** self.high_exponent
        if v >= self.V_lo:
            return self.fit(v)
        ua_lo = self.fit(self.V_lo)
        ratio_lo = ua_lo / (self.cv_air * self.V_lo)
        if ratio_lo < 1.0:
            # the fit is already below the air capacity rate: keep that ratio down to zero flow
            return ua_lo * v / self.V_lo
        return self.cv_air * v * (1.0 + (ratio_lo - 1.0) * v / self.V_lo)

    def free(self, flow: float) -> float:
        return self.natural * max(0.0, 1.0 - max(float(flow), 0.0) / self.V_lo)

    def __call__(self, flow: float) -> float:
        return self.forced(flow) + self.free(flow)

    def forced_fraction(self, flow: float) -> float:
        total = self(flow)
        return self.forced(flow) / total if total > 0.0 else 0.0


@dataclass(frozen=True)
class ConstantUA:
    value: float

    def __call__(self, flow: float) -> float:
        return float(self.value)


@dataclass(frozen=True)
class CoilParams:
    """Lumped description of a water-to-air coil, as in the convection-oriented model.

    m_water : mass of water inside the coil [kg]
    C_body  : heat capacity of the tubes and fins [J/K]
    UA_wb   : water-to-body conductance [W/K] as a function of water mass flow [kg/s]
    UA_ba   : body-to-air conductance [W/K] as a function of air volume flow [m3/s]
    cp_water: specific heat of water [J/(kg K)]
    cv_air  : volumetric heat capacity of air [J/(m3 K)], used for the air outlet temperature
    """

    m_water: float
    C_body: float
    UA_wb: UAFunction
    UA_ba: UAFunction
    cp_water: float = 4180.0
    cv_air: float = 1195.0
    name: str = field(default="coil", compare=False)

    @property
    def C_water(self) -> float:
        return self.m_water * self.cp_water

    def air_outlet_temperature(self, Q: float, V_a: float, T_ai: float) -> float:
        """Mixed air outlet temperature from the heat taken by the forced air stream.

        NaN with no air flow. Free-convection heat (if the UA model separates it)
        does not pass through the outlet.
        """
        if V_a <= 0.0:
            return float("nan")
        frac = getattr(self.UA_ba, "forced_fraction", None)
        share = frac(V_a) if frac is not None else 1.0
        return T_ai + share * Q / (self.cv_air * V_a)

    @staticmethod
    def water_mass_from_tube(d_inner: float, length: float, rho: float = 1000.0) -> float:
        return rho * np.pi * (d_inner / 2.0) ** 2 * length


def dostal2021_fcu() -> CoilParams:
    """Fan coil parameters from the supplemental code of Dostal & Havlena (2021).

    Source: MMFVM_hx_model_demo.mlx in https://github.com/dostaji4/MMFVM-HX-Model
    (MIT licence). The two UA models were fitted to measured FCU data.

    - 15 m of tube with 7 mm inner diameter
    - body heat capacity 2259.2 J/K
    - UA_wb = 43.134 * max(m_kgh, 3) ** 0.29167                [W/K], m in kg/h
    - UA_ba = 21896 V**2 - 3132.3 V + 260.88                   [W/K], V in m3/s

    The air-side polynomial has its minimum near 257 m3/h and climbs back to
    261 W/K at zero air flow, which is not physical. It is used unchanged between
    250 and 450 m3/h, the air-flow range of the paper's demo (the code does not
    state the range of the measured data), and extended outside it by
    `ExtendedAirUA`. Two assumptions of this package, not of the paper:

    - free convection at fan off: 10 W/K, which gives about 14 % of the
      450 m3/h heat output at 100 kg/h;
    - above 450 m3/h, UA grows as V**0.6 (the fit's own chord exponent between
      250 and 450 m3/h, also a typical air-side value for finned tubes).

    The raw polynomial is available as `.UA_ba.fit`.
    """
    cv_air = 1195.0
    return CoilParams(
        m_water=CoilParams.water_mass_from_tube(0.007, 15.0, rho=1000.0),
        C_body=2.2592e3,
        UA_wb=PowerLawUA(a=4.3134e1, b=2.9167e-1, x_min=3.0, unit_scale=3600.0),
        UA_ba=ExtendedAirUA(
            fit=PolynomialUA(coeffs=(2.6088e2, -3.1323e3, 2.1896e4), unit_scale=1.0),
            V_lo=250.0 / 3600.0,
            V_hi=450.0 / 3600.0,
            natural=10.0,
            cv_air=cv_air,
        ),
        cp_water=4180.0,
        cv_air=cv_air,
        name="Dostal & Havlena 2021 FCU",
    )
