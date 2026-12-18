"""One-dimensional conduction through layered constructions, as RC networks.

The discretisation follows Buildings.HeatTransfer.Conduction.SingleLayer and
MultiLayer of the Modelica Buildings Library (BSD licence, see
validation/modelica_buildings/LICENSE.txt), so that floors built here can be
compared with that library node for node:

* a layer of thickness x has nSta states; by default
  nSta = max(1, ceil(3 * x sqrt(c rho / k) / 331.4));
* a stack of layers has a state at its two outer surfaces if asked for, and
  none at the interfaces between layers;
* masses and resistances are split between the states as in SingleLayer.

A layer with rho * c == 0 is a pure resistance (no state).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    name: str
    k: float  # thermal conductivity [W/(m K)]
    rho: float  # density [kg/m3]
    c: float  # specific heat capacity [J/(kg K)]


@dataclass(frozen=True)
class Layer:
    material: Material
    thickness: float  # [m]
    n_states: int | None = None  # None: from the material (Modelica rule)

    @property
    def R(self) -> float:
        """Thermal resistance of one square metre [m2 K/W]."""
        return self.thickness / self.material.k

    @property
    def heat_capacity(self) -> float:
        """Heat capacity of one square metre [J/(m2 K)]."""
        return self.thickness * self.material.rho * self.material.c

    @property
    def massive(self) -> bool:
        return self.heat_capacity > 0.0

    def states(self) -> int:
        if not self.massive:
            return 0
        if self.n_states is not None:
            return int(self.n_states)
        m = self.material
        pi_mat = self.thickness * math.sqrt(m.c * m.rho / m.k)
        return max(1, int(math.ceil(3 * pi_mat / 331.4)))


def single_layer(R: float, C: float, n_sta: int, state_a: bool, state_b: bool) -> tuple[list[float], list[float]]:
    """Resistances (n+1, from surface a to b) and capacities (n) of one layer.

    Same split as Buildings.HeatTransfer.Conduction.SingleLayer; R and C are
    totals of the layer.
    """
    n = max(n_sta, 2 if (state_a or state_b) else 1)
    nR = n + 1
    idx = range(1, nR + 1)
    if state_a and state_b:
        if n == 2:
            r = [0.0 if i in (1, nR) else R / (n - 1) for i in idx]
            m = [1.0 / (2 * (n - 1))] * n
        else:
            r = [0.0 if i in (1, nR) else (R / (2 * (n - 2)) if i in (2, nR - 1) else R / (n - 2)) for i in idx]
            if n == 3:
                m = [1.0 / (2 * (n - 1)) if i in (1, n) else 1.0 / (n - 1) for i in range(1, n + 1)]
            else:
                m = [1.0 / (2 * (n - 2)) if i in (1, 2, n - 1, n) else 1.0 / (n - 2) for i in range(1, n + 1)]
    elif state_a:
        r = [0.0 if i == 1 else (R / (2 * (n - 1)) if i in (2, nR) else R / (n - 1)) for i in idx]
        m = [1.0 / (2 * (n - 1)) if i in (1, 2) else 1.0 / (n - 1) for i in range(1, n + 1)]
    elif state_b:
        r = [0.0 if i == nR else (R / (2 * (n - 1)) if i in (1, nR - 1) else R / (n - 1)) for i in idx]
        m = [1.0 / (2 * (n - 1)) if i in (n, n - 1) else 1.0 / (n - 1) for i in range(1, n + 1)]
    else:
        r = [R / (2 * n) if i in (1, nR) else R / n for i in idx]
        m = [1.0 / n] * n
    return r, [C * f for f in m]


@dataclass
class Stack:
    """RC chain of a stack of layers, from surface a to surface b, for an area A.

    capacities : one per state [J/K]
    resistances: len(capacities) + 1 values [K/W]: from surface a to the first
                 state, between consecutive states, from the last state to
                 surface b (0 where a state sits on the surface)
    """

    capacities: list
    resistances: list


def stack(layers, area: float, state_a: bool = True, state_b: bool = True) -> Stack:
    """Discretise layers (from a to b) like Buildings.HeatTransfer.Conduction.MultiLayer."""
    layers = list(layers)
    caps: list[float] = []
    res: list[float] = [0.0]
    for i, lay in enumerate(layers):
        R = lay.R / area
        if not lay.massive:
            res[-1] += R
            continue
        sa = state_a and i == 0
        sb = state_b and i == len(layers) - 1
        r, c = single_layer(R, lay.heat_capacity * area, lay.states(), sa, sb)
        res[-1] += r[0]
        res.extend(r[1:])
        caps.extend(c)
        # the next layer adds its first resistance to the last entry
    if state_a and layers and not layers[0].massive:
        raise ValueError("a state at surface a needs a massive first layer")
    if state_b and layers and not layers[-1].massive:
        raise ValueError("a state at surface b needs a massive last layer")
    return Stack(caps, res)
