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

    Note: the air-side polynomial has its minimum near 257 m3/h, so it should
    only be trusted inside the range it was fitted on.
    """
    return CoilParams(
        m_water=CoilParams.water_mass_from_tube(0.007, 15.0, rho=1000.0),
        C_body=2.2592e3,
        UA_wb=PowerLawUA(a=4.3134e1, b=2.9167e-1, x_min=3.0, unit_scale=3600.0),
        UA_ba=PolynomialUA(coeffs=(2.6088e2, -3.1323e3, 2.1896e4), unit_scale=1.0),
        cp_water=4180.0,
        cv_air=1195.0,
        name="Dostal & Havlena 2021 FCU",
    )
