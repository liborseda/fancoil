"""Linear building model: energy balance, consistency, and the floor circuit against FloorLoop."""

import numpy as np
import pytest

from fancoil.building import H_FLOOR_EN1264, H_RAD, Building
from fancoil.floor import FloorLoop, FloorSpec

T_B = {"outdoor": 0.0, "ground": 8.0, "neighbour": 10.0}


def two_rooms(**over):
    spec = {
        "zones": [{"id": "a", "volume": 40.0}, {"id": "b", "volume": 30.0}],
        "boundaries": [{"id": "outdoor", "R_s": 0.04}, {"id": "ground", "R_s": 0.0}, {"id": "neighbour", "R_s": 0.13}],
        "constructions": {
            "ext": [["plaster", 0.02], ["solid brick", "$brick"], ["plaster", 0.02]],
            "int": [["plaster", 0.015], ["solid brick", 0.15], ["plaster", 0.015]],
            "roof": [["gypsum board", 0.0125], ["PIR", 0.18]],
        },
        "walls": [
            {"zone": "a", "construction": "ext", "area": 12, "to": "outdoor"},
            {"zone": "a", "construction": "ext", "area": 8, "to": "outdoor"},  # merged with the one above
            {"zone": "b", "construction": "ext", "area": 15, "to": "neighbour"},
            {"zone": "b", "construction": "roof", "area": 14, "to": "outdoor", "position": "roof", "R_out": 0.1},
            {"zone": "a", "construction": "int", "area": 10, "other": "b"},
        ],
        "windows": [{"zone": "a", "area": 3, "U": 1.0}, {"zone": "b", "area": 2, "U": "$U_window", "kind": "door"}],
        "openings": [{"a": "a", "b": "b", "width": 0.8, "height": 1.97}],
        "air_links": [{"a": "a", "b": "b", "G": 5.0}],
        "floors": [
            {"zone": "a", "area": 15, "covering": "none", "insulation": ["EPS", 0.18],
             "below": [["concrete", 0.1], ["soil", 1.0, 3]], "to": "ground"},
            {"zone": "b", "area": 12, "covering": "$cov", "insulation": ["EPS", 0.12], "below": [["softwood", 0.025], ["R", 0.17], ["gypsum board", 0.0125]],
             "to": {"a": 1.0}},
        ],
        "circuits": [{"id": "c1", "segments": [{"zone": "a", "area": 9}, {"zone": "b", "area": 12}]},
                     {"id": "c2", "segments": [{"zone": "a", "area": 6}]}],
        "gains": [{"id": "stove", "zone": "a", "convective": 0.5}],
        "params": {"brick": 0.45, "U_window": {"value": 1.2}, "cov": "ceramic tiles"},
    }
    spec.update(over)
    return spec


@pytest.mark.parametrize("strips", [1, 3])
def test_steady_energy_balance(strips):
    b = Building(two_rooms(), {"strips": strips})
    u = b.u(T_B, 35.0, {"stove": 500.0})
    x = b.steady(u, True)
    y = dict(zip(b.output_names, b.outputs(x, u, True)))
    loss = sum(v for k, v in y.items() if k.startswith("loss."))
    assert y["Q_floor"] > 300
    assert loss == pytest.approx(y["Q_floor"] + 500.0, rel=1e-9)
    assert y["Q_floor"] == pytest.approx(y["c1.Q"] + y["c2.Q"], rel=1e-12)
    for c in b.circuits:  # the circuit heat is what the water loses
        W = c.flow_lpm / 60 * b.p["rho_water"] / 1000 * b.p["cp_water"]
        assert y[f"{c.id}.Q"] == pytest.approx(W * (35.0 - y[f"{c.id}.T_return"]), rel=1e-9)


def test_heat_needed_matches_losses():
    b = Building(two_rooms())
    u = b.u(T_B, 0.0)
    x, Q = b.steady_air(u, 20.0)
    y = dict(zip(b.output_names, b.outputs(x, u, False)))
    assert y["a.air"] == pytest.approx(20.0) and y["b.air"] == pytest.approx(20.0)
    assert Q.sum() == pytest.approx(sum(v for k, v in y.items() if k.startswith("loss.")), rel=1e-9)


def test_simulation_reaches_steady_state():
    b = Building(two_rooms(), {"air_change": 0.5})
    r = b.simulate(60, 3600.0, T_B, 15.0, supply=(32.0, 0.0, 32.0))
    u = b.u(T_B, 32.0)
    y = b.outputs(b.steady(u, True), u, True)
    assert np.max(np.abs(r["Y"][-1] - y)) < 0.05 * max(1.0, np.max(np.abs(y)) / 100)
    # supply ramp and the start time
    r = b.simulate(3, 600.0, T_B, 15.0, t_on_h=12, supply=(25.0, 5.0, 33.0))
    assert not r["heating"][0] and r["heating"][-1]
    i_s = len(b.boundaries)
    assert r["U"][-1, i_s] == pytest.approx(33.0)
    assert r["U"][72 + 36, i_s] == pytest.approx(25.0 + 5.0 * (108 * 600 - 12 * 3600) / 86400)


def test_discretisation_is_exact():
    b = Building(two_rooms())
    u = b.u(T_B, 35.0)
    x0, _ = b.steady_air(b.u(T_B, 0.0), 12.0)
    P1, G1 = b.discretized(3600.0, True)
    P2, G2 = b.discretized(600.0, True)
    x1 = P1 @ x0 + G1 @ u
    x2 = x0
    for _ in range(6):
        x2 = P2 @ x2 + G2 @ u
    assert np.max(np.abs(x1 - x2)) < 1e-9


def _slab(strips):
    A = 15.7
    spec = {
        "zones": [{"id": "r", "volume": 40.0}],
        "boundaries": [{"id": "room", "R_s": 0.0}, {"id": "below", "R_s": 0.0}],
        "constructions": {},
        "windows": [{"zone": "r", "area": 1e6, "U": 1e3, "to": "room"}],  # holds air and radiant temperature
        "floors": [{"zone": "r", "area": A, "covering": "none", "insulation": ["EPS", 0.18], "below": [], "to": "below", "R_out": 0.17}],
        "circuits": [{"id": "c", "segments": [{"zone": "r", "area": A}]}],
    }
    b = Building(spec, {"pipe_cover": 0.06 - 0.008, "screed_thickness": 0.06, "air_change": 0.0, "flow_lpm": 1.5, "strips": strips})
    fs = FloorSpec(area=A, spacing=0.15, pipe="PE-Xa 16x2", screed="anhydrite screed", screed_thickness=0.06,
                   covering="none", insulation="EPS", insulation_thickness=0.18, R_below=0.17)
    return b, fs


class _LinearFloor(FloorLoop):
    def conductances(self, T_air, T_rad, T_below, T_nodes=None):
        g = super().conductances(T_air, T_rad, T_below, T_nodes)
        a = self.spec.area / self.M
        g[:, self.i_surface, 0] = H_FLOOR_EN1264 * a
        g[:, self.i_surface, 1] = H_RAD * a
        return g


def test_meander_strips_converge_to_floorloop():
    b, fs = _slab(10)
    m = 1.5 / 60 * 0.994
    assert b.circuits[0].UA == pytest.approx(fs.UA_wb(m), rel=1e-12)
    st = _LinearFloor(fs, n_parcels=40).steady_state(m, 35.0, 20.0, 20.0, 10.0)
    u = b.u({"room": 20.0, "below": 10.0}, 35.0)
    y = dict(zip(b.output_names, b.outputs(b.steady(u, True), u, True)))
    assert y["c.Q"] == pytest.approx(st.Q + st.Q_down, rel=3e-3)
    assert y["c.T_return"] == pytest.approx(st.T_return, abs=0.03)
    # one node per room (spiral layout) gives less heat than the meander without lateral conduction
    b1, _ = _slab(1)
    y1 = dict(zip(b1.output_names, b1.outputs(b1.steady(u, True), u, True)))
    assert 0.85 < y1["c.Q"] / y["c.Q"] < 0.95


def test_warm_up_against_floorloop():
    b, fs = _slab(4)
    m = 1.5 / 60 * 0.994
    fl = _LinearFloor(fs, n_parcels=40)
    fl.reset(20.0, np.full((fl.M, fl.K), 20.0))
    u = b.u({"room": 20.0, "below": 10.0}, 35.0)
    x, _ = b.steady_air(b.u({"room": 20.0, "below": 20.0}, 0.0), 20.0)
    Phi, Gam = b.discretized(60.0, True)
    i_f = b.output_names.index("r.floor")
    for k in range(1, 6 * 60 + 1):
        fl.advance(60.0, m, 35.0, 20.0, 20.0, 10.0)
        x = Phi @ x + Gam @ u
        if k % 60 == 0:
            assert b.outputs(x, u, True)[i_f] == pytest.approx(fl.T_surface.mean(), abs=0.12)
