"""Tests of the device-independent core (fancoil.core)."""

import ast
from pathlib import Path

import numpy as np
import pytest

from fancoil.core import (
    BodyNetwork,
    ConductanceHold,
    Layer,
    Material,
    ParcelExchanger,
    reg_nonzero_power,
    single_layer,
    stack,
)

CORE = Path(__file__).resolve().parents[1] / "src" / "fancoil" / "core"


def test_core_is_self_contained():
    """The core may import only NumPy, the standard library and itself."""
    for path in CORE.glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level == 0:
                    assert node.module.split(".")[0] in {"__future__", "dataclasses", "numpy", "math", "functools"}, (path.name, node.module)
                else:
                    assert node.level == 1, (path.name, node.module)  # only siblings inside core
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] in {"numpy", "math"}, (path.name, alias.name)


def _three_node_exchanger(N, nwb, seed=0):
    rng = np.random.default_rng(seed)
    body = BodyNetwork(capacities=(4000.0, 9000.0, 2500.0), links=((0, 1, 80.0), (1, 2, 30.0)))
    ex = ParcelExchanger(water_mass=3.0, body=body, n_sinks=2, n_parcels=N, parcels_per_cell=nwb)
    g = rng.uniform(0.0, 4.0, size=(ex.M, 3, 2))
    g[:, 0, :] = 0.0  # node 0 only touches the water
    return ex, g


@pytest.mark.parametrize("N,nwb", [(12, 1), (24, 3), (5, 5)])
def test_generic_network_steady_state_is_a_fixed_point(N, nwb):
    ex, g = _three_node_exchanger(N, nwb)
    m, ua, T_in, sinks = 0.04, 150.0, 55.0, [20.0, 18.0]
    ex.reset_steady(m, T_in, sinks, ua, g)
    z0 = ex.z.copy()
    vals = ex.steady(m, ua, g).evaluate(T_in, sinks)
    for _ in range(7):
        step = ex.advance(13.7, m, T_in, sinks, ua, g)
    assert np.max(np.abs(ex.T_nodes.ravel() - z0[ex.ib])) < 1e-9
    assert step.T_out == pytest.approx(vals.T_out, abs=1e-9)
    np.testing.assert_allclose(step.Q, vals.Q_sinks, rtol=1e-9)
    # energy: what the water lost went to the sinks
    assert m * ex.cp_water * (T_in - vals.T_out) == pytest.approx(vals.Q, rel=1e-10)


def test_generic_network_conserves_energy():
    ex, g = _three_node_exchanger(18, 2, seed=1)
    rng = np.random.default_rng(2)
    ex.reset(30.0, [30.0, 25.0, 22.0])
    e0 = ex.stored_energy()
    for _ in range(150):
        m = rng.choice([0.0, rng.uniform(0.005, 0.08)])
        ex.advance(rng.uniform(1.0, 40.0), m, rng.uniform(30, 70), rng.uniform(15, 25, size=2), rng.uniform(50, 300),
                   g * rng.uniform(0.5, 1.5))
    gained = ex.energy_in - ex.energy_out - ex.energy_to_sinks.sum()
    # Not exact: the water inside weighs the leaving parcel by (1 - p), so the
    # energy is no linear invariant of the Magnus step; the error vanishes with
    # the segment length and is largest for slow flows (long segments) with
    # strong coupling, where the first-order exponential is used.
    assert ex.stored_energy() - e0 == pytest.approx(gained, rel=1e-3)


def test_energy_balance_with_steady_flow():
    ex, g = _three_node_exchanger(18, 2, seed=1)
    ex.reset(30.0, [30.0, 25.0, 22.0])
    e0 = ex.stored_energy()
    for _ in range(100):
        ex.advance(10.0, 0.05, 60.0, [20.0, 18.0], 150.0, g)
    gained = ex.energy_in - ex.energy_out - ex.energy_to_sinks.sum()
    assert ex.stored_energy() - e0 == pytest.approx(gained, rel=1e-6)


def test_single_node_matches_steady_profile_without_flow():
    body = BodyNetwork.single(5000.0)
    ex = ParcelExchanger(water_mass=2.0, body=body, n_sinks=1, n_parcels=10)
    g = np.full((ex.M, 1, 1), 2.0)
    ex.reset_steady(0.0, 50.0, 20.0, 100.0, g)
    np.testing.assert_allclose(ex.T_nodes, 20.0)
    np.testing.assert_allclose(ex.T_water[1:], 20.0)


def test_reg_nonzero_power():
    x = np.array([-3.0, -0.5, 0.06, 2.0])
    np.testing.assert_allclose(reg_nonzero_power(x, 0.3, 0.05), np.abs(x) ** 0.3)
    d = 0.05
    below = reg_nonzero_power(d * (1 - 1e-9), 0.3, d)
    assert below == pytest.approx(d**0.3, rel=1e-6)
    assert 0 < reg_nonzero_power(0.0, 0.3, d) < d**0.3


@pytest.mark.parametrize("state_a,state_b", [(True, True), (True, False), (False, True), (False, False)])
@pytest.mark.parametrize("n", [1, 2, 5])
def test_single_layer_totals(state_a, state_b, n):
    R, C = 0.4, 12000.0
    res, caps = single_layer(R, C, n, state_a, state_b)
    n_eff = max(n, 2 if (state_a or state_b) else 1)  # a state on a surface needs a second one
    assert len(res) == n_eff + 1 and len(caps) == n_eff
    assert sum(res) == pytest.approx(R)
    assert sum(caps) == pytest.approx(C)
    assert (res[0] == 0.0) == state_a
    assert (res[-1] == 0.0) == state_b


def test_stack_totals_and_massless_layers():
    concrete = Material("concrete", 2.0, 2400.0, 1000.0)
    film = Material("film", 0.2, 0.0, 0.0)
    layers = (Layer(concrete, 0.1, 3), Layer(film, 0.002), Layer(concrete, 0.05, 2))
    st = stack(layers, area=8.0, state_a=True, state_b=True)
    assert len(st.capacities) == 5
    assert sum(st.capacities) == pytest.approx(2400.0 * 1000.0 * 0.15 * 8.0)
    assert sum(st.resistances) == pytest.approx((0.1 / 2.0 + 0.002 / 0.2 + 0.05 / 2.0) / 8.0)
    assert st.resistances[0] == 0.0 and st.resistances[-1] == 0.0
    assert len(st.resistances) == len(st.capacities) + 1


def test_layer_state_count_follows_the_modelica_rule():
    # Buildings.HeatTransfer.Data.BaseClasses.Material: nSta = max(nStaMin, ceil(nStaRef * sqrt(piRef / piMat)))
    thin = Layer(Material("x", 1.0, 2000.0, 1000.0), 0.01)
    thick = Layer(Material("x", 1.0, 2000.0, 1000.0), 0.3)
    assert thin.states() >= 1
    assert thick.states() > thin.states()
    assert Layer(Material("x", 1.0, 2000.0, 1000.0), 0.3, n_states=2).states() == 2


def test_conductance_hold():
    hold = ConductanceHold(0.01)
    g = np.full((4, 1, 2), 3.0)
    g1, k1 = hold(g)
    g2, k2 = hold(g * 1.005)
    assert k2 == k1 and g2 is g1
    g3, k3 = hold(g * 1.02)
    assert k3 != k1
    np.testing.assert_allclose(g3, g * 1.02)
    # a conductance switching on or off always refreshes
    g4 = g3.copy()
    g4[0, 0, 0] = 0.0
    assert hold(g4)[1] != k3
    off = ConductanceHold(0.0)
    assert off(g)[1] is None and off(g)[1] is None
