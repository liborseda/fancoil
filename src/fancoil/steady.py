"""Exact steady-state solution of the dry convection-oriented coil model.

In steady state the body temperature follows the water temperature locally,

    UA_wb (Tw - Tb) = UA_ba (Tb - Ta),

and the water temperature decays exponentially along the normalised tube
length x in [0, 1]:

    Tw(x) = Ta + (Twi - Ta) * exp(-NTU x),   NTU = UA / (m cp),
    1/UA = 1/UA_wb + 1/UA_ba.

The air temperature seen by the body is the inlet air temperature (the
air-side temperature change is absorbed in the fitted UA_ba), exactly as in
Dostal & Havlena.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import CoilParams


def series_ua(ua_wb: float, ua_ba: float) -> float:
    total = ua_wb + ua_ba
    return ua_wb * ua_ba / total if total > 0 else 0.0


@dataclass(frozen=True)
class SteadyState:
    Q: float  # heat delivered to the air [W]
    T_wo: float  # water outlet temperature [degC]
    T_ao: float  # air outlet temperature [degC]
    NTU: float
    effectiveness: float
    UA_wb: float
    UA_ba: float
    T_wi: float
    T_ai: float

    def water_profile(self, x: np.ndarray) -> np.ndarray:
        return self.T_ai + (self.T_wi - self.T_ai) * np.exp(-self.NTU * np.asarray(x))

    def body_profile(self, x: np.ndarray) -> np.ndarray:
        total = self.UA_wb + self.UA_ba
        r = self.UA_wb / total if total > 0 else 1.0
        return self.T_ai + r * (self.water_profile(x) - self.T_ai)


def steady_state(params: CoilParams, m_w: float, V_a: float, T_wi: float, T_ai: float) -> SteadyState:
    ua_wb = params.UA_wb(m_w)
    ua_ba = params.UA_ba(V_a)
    ua = series_ua(ua_wb, ua_ba)
    if m_w <= 0:
        ntu = np.inf
        eff = 1.0
        q = 0.0
        t_wo = T_ai
    else:
        ntu = ua / (m_w * params.cp_water)
        eff = 1.0 - np.exp(-ntu)
        q = m_w * params.cp_water * eff * (T_wi - T_ai)
        t_wo = T_wi - q / (m_w * params.cp_water)
    t_ao = T_ai + q / (params.cv_air * V_a) if V_a > 0 else np.nan
    return SteadyState(q, t_wo, t_ao, ntu, eff, ua_wb, ua_ba, T_wi, T_ai)
