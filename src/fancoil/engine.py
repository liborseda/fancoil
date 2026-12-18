"""Fan coil on top of the generic parcel exchanger (`fancoil.core`).

This is the dry coil of Dostal & Havlena (ICCA 2016; Mathematics 9(20) 2609,
2021): the water is a train of N parcels that moves through M body (tube +
fin) cells, and the body gives heat to the air at its inlet temperature with
a conductance UA_ba that depends on the air flow. In terms of the core: one
body node per cell and one sink, the inlet air.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .core.exchanger import ParcelExchanger, BodyNetwork
from .params import CoilParams


@dataclass
class StepResult:
    Q: float  # mean heat rate to the air over the step [W]
    T_wo: float  # mean water outlet temperature over the step [degC] (the outlet-end water if no flow)
    T_ao: float  # mean air outlet temperature [degC]
    exits: list = field(default_factory=list)  # (time, temperature) of parcels that finished leaving


class ParcelCoil(ParcelExchanger):
    """Dry water-to-air coil with Lagrangian water parcels over a fixed body mesh."""

    def __init__(
        self,
        params: CoilParams,
        n_parcels: int = 20,
        parcels_per_cell: int = 1,
        magnus_order: int = 2,
        ss_correction: bool = True,
    ):
        self.params = params
        super().__init__(
            water_mass=params.m_water,
            body=BodyNetwork.single(params.C_body),
            n_sinks=1,
            n_parcels=n_parcels,
            parcels_per_cell=parcels_per_cell,
            cp_water=params.cp_water,
            magnus_order=magnus_order,
            ss_correction=ss_correction,
        )

    def _g(self, ua_ba: float) -> np.ndarray:
        return np.full((self.M, 1, 1), ua_ba / self.M)

    def reset_steady(self, m_w: float, V_a: float, T_wi: float, T_ai: float) -> None:
        """Start from the exact steady state for constant inputs (at phase 0).

        With the steady-state correction this is a fixed point of the model;
        without it the model settles to its own, slightly different, steady state.
        With no water flow the steady state is the whole coil at the air temperature.
        """
        p = self.params
        m_w = max(float(m_w), 0.0)
        super().reset_steady(m_w, float(T_wi), [float(T_ai)], p.UA_wb(m_w), self._g(p.UA_ba(V_a)))

    @property
    def T_body(self) -> np.ndarray:
        return self.z[self.ib].copy()

    @property
    def energy_to_air(self) -> float:
        return float(self.energy_to_sinks[0])

    def heat_rate(self, V_a: float, T_ai: float) -> float:
        ua_cell = self.params.UA_ba(V_a) / self.M
        return float(ua_cell * (self.z[self.ib] - T_ai).sum())

    def advance(self, dt: float, m_w: float, V_a: float, T_wi: float, T_ai: float) -> StepResult:
        """Advance by dt seconds with inputs held constant over the step."""
        p = self.params
        m_w = max(float(m_w), 0.0)
        ua_wb, ua_ba = p.UA_wb(m_w), p.UA_ba(V_a)
        step = super().advance(dt, m_w, T_wi, [T_ai], ua_wb, self._g(ua_ba), cache_key=ua_ba)
        q = float(step.Q[0])
        t_ao = p.air_outlet_temperature(q, V_a, T_ai)
        return StepResult(q, step.T_out, t_ao, step.exits)
