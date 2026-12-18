"""Tests of the radiator and floor-heating models and of the Modelica cross-checks."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fancoil.core import Layer, Material
from fancoil.floor import COVERINGS, PIPES, FloorLoop, FloorSpec, Pipe, fictitious_resistance, pipe_nusselt
from fancoil.modelica import RadiatorEN442_2, read_reference
from fancoil.radiator import Radiator, RadiatorSpec, en442_output, korado, korado_catalogue, korado_lines

REF = Path(__file__).resolve().parents[1] / "validation" / "modelica_buildings"
K0 = 273.15


# ------------------------------------------------------------------ catalogue
def test_catalogue_has_all_lines_and_sane_values():
    cat = korado_catalogue()
    lines = cat["lines"]
    assert len(lines) >= 50
    count = 0
    for entry in lines.values():
        for t, heights in entry["types"].items():
            assert len(t) == 2 and t.isdigit()
            for h, (qn, n) in heights.items():
                assert 100 <= int(h) <= 3000
                assert 50 < qn < 10000, (entry["name"], t, h, qn)
                assert 1.1 < n < 1.6, (entry["name"], t, h, n)
                count += 1
    assert count > 1000
    assert "RADIK VK" in korado_lines().values()


def test_korado_lookup():
    spec = korado(22, 600, 1000)
    assert spec.Q_nominal == pytest.approx(1679.0)
    assert spec.n == pytest.approx(1.3353, abs=1e-4)
    assert set(spec.info["estimated"]) == {"water_volume", "mass", "radiant_fraction", "ua_wb"}
    own = korado(22, 600, 1000, water_volume=6.0, mass=30.0)
    assert own.water_volume == 6.0 and "mass" not in own.info["estimated"]
    with pytest.raises(KeyError):
        korado(22, 123, 1000)


def test_en442_output():
    assert en442_output(1000.0, 1.3, 75, 65, 20) == pytest.approx(1000.0)
    lmtd = ((55 - 45) / math.log(35 / 25)) / 49.83
    assert en442_output(1000.0, 1.3, 55, 45, 20, method="lmtd") == pytest.approx(1000.0 * lmtd**1.3, rel=1e-3)
    # Korado's calculator: the arithmetic mean once (T_r - T_a) / (T_s - T_a) >= 0.7, against 50 K
    assert en442_output(1000.0, 1.3, 55, 45, 20) == pytest.approx(1000.0 * (30.0 / 50.0) ** 1.3, rel=1e-3)
    assert en442_output(1000.0, 1.3, 70, 40, 20) == pytest.approx(
        1000.0 * (((70 - 40) / math.log(50 / 20)) / 49.83) ** 1.3, rel=1e-3)


# ------------------------------------------------------------------ radiator
def test_every_catalogue_radiator_calibrates():
    """All product lines, types and heights: the model gives Q_N at 75/65/20."""
    worst = 0.0
    for code, entry in korado_catalogue()["lines"].items():
        for t, heights in entry["types"].items():
            for h in heights:
                spec = korado(t, int(h), 1000, line=code)
                st = Radiator(spec, n_parcels=10).steady_state(spec.m_nominal, 75.0, 20.0)
                worst = max(worst, abs(st.Q / spec.Q_nominal - 1.0))
                assert st.T_return == pytest.approx(65.0, abs=1e-6), (code, t, h)
    assert worst < 1e-9


def test_radiator_follows_en442_at_other_temperatures():
    spec = korado(22, 600, 1000)
    rad = Radiator(spec)
    for ts, tr in [(90, 70), (70, 55), (55, 45), (45, 35), (35, 30)]:
        q_cat = spec.output(ts, tr, 20.0)
        m = q_cat / (spec.cp_water * (ts - tr))
        st = rad.steady_state(m, ts, 20.0)
        assert st.Q == pytest.approx(q_cat, rel=0.025), (ts, tr)


def test_radiator_steady_state_is_a_fixed_point_and_conserves_energy():
    spec = korado(22, 600, 1200)
    rad = Radiator(spec, g_rtol=0.0)
    st = rad.reset_steady(0.03, 60.0, 21.0, 19.0)
    t0 = rad.T_steel.copy()
    for _ in range(10):
        step = rad.advance(30.0, 0.03, 60.0, 21.0, 19.0)
    assert np.max(np.abs(rad.T_steel - t0)) < 1e-9
    assert step.Q == pytest.approx(st.Q, rel=1e-9)
    assert step.Q_conv + step.Q_rad == pytest.approx(step.Q)
    rad.reset(15.0)
    e0 = rad.stored_energy()
    for k in range(240):
        rad.advance(15.0, 0.03 if k < 120 else 0.0, 60.0, 21.0, 19.0)
    gained = rad.energy_in - rad.energy_out - rad.energy_to_sinks.sum()
    assert rad.stored_energy() - e0 == pytest.approx(gained, rel=1e-4)  # O(dt^2), see test_core


def _dymola_radiator():
    ref = read_reference(REF / "Buildings_Fluid_HeatExchangers_Radiators_Examples_RadiatorEN442_2.txt")
    return ref["time"], -ref["rad1.Q_flow"]


def _run_radiator_example(advance, m_nominal, t, n_sub):
    """The Modelica example: 40 degC water at nominal flow for one hour, then no flow.

    Dymola stores instantaneous values; the last sub-step of every sample
    interval is 1 s long, and its mean heat flow stands for the value at the sample.
    """
    q = [0.0]
    for k in range(1, len(t)):
        sub = np.concatenate([np.linspace(t[k - 1], t[k] - 1.0, n_sub), [t[k]]])
        for a, b in zip(sub[:-1], sub[1:]):
            last = advance(b - a, m_nominal if 0.5 * (a + b) < 3600 else 0.0)
        q.append(last)
    return np.array(q)


def test_modelica_radiator_port_matches_dymola():
    t, q_ref = _dymola_radiator()
    port = RadiatorEN442_2(500.0, 40.0, 30.0, 20.0)
    q = _run_radiator_example(lambda dt, m: port.advance(dt, m, 40.0, 20.0, h=0.5)[0], port.m_flow_nominal, t, 36)
    assert np.max(np.abs(q - q_ref)) < 1.5  # W, of 500 W


def test_parcel_radiator_against_dymola():
    t, q_ref = _dymola_radiator()
    port = RadiatorEN442_2(500.0, 40.0, 30.0, 20.0)
    spec = RadiatorSpec("Modelica example", Q_nominal=500.0, n=1.24, water_volume=port.VWat * 1e3, mass=port.mDry,
                        radiant_fraction=0.35, T_supply_nominal=40.0, T_return_nominal=30.0, T_air_nominal=20.0,
                        ua_wb_ratio=1000.0, c_steel=500.0, rho_water=995.586, cp_water=4184.0)
    rad = Radiator(spec, n_parcels=40)
    rad.reset(20.0)
    q = _run_radiator_example(lambda dt, m: rad.advance(dt, m, 40.0, 20.0).Q, spec.m_nominal, t, 12)
    # Dymola's 5 mixed volumes smear the warm-up front; the parcel model does not.
    assert np.max(np.abs(q - q_ref)) < 20.0
    assert np.sqrt(np.mean((q - q_ref) ** 2)) < 6.0
    assert abs(q[-1] - q_ref[-1]) < 2.0  # the cool-down without flow


# ------------------------------------------------------------------ floor
def test_pipe_helpers():
    assert pipe_nusselt(100.0, 5.0, 1e-6) == pytest.approx((3.66**3 + 0.7**3) ** (1 / 3), rel=1e-3)
    for re in (2300.0, 1e4):
        assert pipe_nusselt(re * (1 - 1e-9), 5.0, 1e-3) == pytest.approx(pipe_nusselt(re * (1 + 1e-9), 5.0, 1e-3), rel=1e-5)
    r10 = fictitious_resistance(0.10, 0.016, 1.2, 0.035, 0.05)
    r20 = fictitious_resistance(0.20, 0.016, 1.2, 0.035, 0.05)
    assert 0 < r10 < r20


def test_floor_parameters_change_the_output():
    base = FloorSpec(area=15.0)
    m = 0.05

    def q(**kw):
        return FloorLoop(replace(base, **kw)).steady_state(m, 35.0, 20.0).Q / 15.0

    q0 = q()
    assert 45.0 < q0 < 80.0  # W/m2 at 35 degC supply, 20 degC room
    assert q(covering="carpet") < q(covering="laminate") < q0 < q(covering="none")
    assert q(spacing=0.10) > q0 > q(spacing=0.25)
    assert q(screed_thickness=0.045) > q0
    assert q(pipe="PE-Xa 20x2") > q0
    assert q(screed="anhydrite screed") > q0
    # insulation acts on the heat going down
    down = [FloorLoop(replace(base, insulation_thickness=d)).steady_state(m, 35.0, 20.0).Q_down for d in (0.03, 0.1)]
    assert down[0] > down[1] > 0
    assert set(COVERINGS) >= {"none", "ceramic tiles", "laminate", "carpet"} and "PE-Xa 16x2" in PIPES


@pytest.mark.parametrize("surface", ["en1264", "detailed"])
def test_floor_steady_state_is_a_fixed_point(surface):
    spec = FloorSpec(area=12.0, surface=surface, below=(Layer(Material("concrete", 2.0, 2400.0, 1000.0), 0.15),))
    fl = FloorLoop(spec, g_rtol=0.0)
    st = fl.reset_steady(0.04, 33.0, 20.0, 19.0, 16.0)
    z0 = fl.T_nodes.copy()
    for _ in range(5):
        step = fl.advance(120.0, 0.04, 33.0, 20.0, 19.0, 16.0)
    assert np.max(np.abs(fl.T_nodes - z0)) < 1e-8
    assert step.Q == pytest.approx(st.Q, rel=1e-8)
    assert step.Q_down == pytest.approx(st.Q_down, rel=1e-8)
    assert step.T_return == pytest.approx(st.T_return, abs=1e-8)


def test_floor_energy_balance():
    fl = FloorLoop(FloorSpec(area=15.0))
    fl.reset(15.0)
    e0 = fl.stored_energy()
    for k in range(120):
        fl.advance(60.0, 0.05 if k < 80 else 0.0, 35.0, 20.0, 20.0, 10.0)
    gained = fl.energy_in - fl.energy_out - fl.energy_to_sinks.sum()
    assert fl.stored_energy() - e0 == pytest.approx(gained, rel=1e-6)


def modelica_slab_spec(**kw) -> FloorSpec:
    """Buildings.Fluid.HeatExchangers.RadiantSlabs.Examples.StepResponseFiniteDifference."""
    return FloorSpec(
        area=10.0,
        spacing=0.2,
        pipe=Pipe("PEX (RadTest)", 0.025, 0.0025, 0.35),
        screed=Material("concrete (example)", 1.13, 1400.0, 1000.0),
        screed_thickness=0.08,
        screed_states=5,
        covering="none",
        insulation=Material("insulation (example)", 0.04, 10.0, 1400.0),
        insulation_thickness=0.05,
        below=(Layer(Material("concrete (slab)", 1.8, 2400.0, 1100.0), 0.2),),
        surface="detailed",
        emissivity=1.0 / (1 / 0.7 + 1 / 0.7 - 1),  # BodyRadiation between two grey surfaces
        below_surface=True,
        cp_water=4184.0,
        rho_water=995.586,
        mu_water=1e-3,
        k_water=0.598,
        **kw,
    )


def test_floor_against_modelica_slab_step_response():
    ref = read_reference(REF / "Buildings_Fluid_HeatExchangers_RadiantSlabs_Examples_StepResponseFiniteDifference.txt")
    t = ref["time"]
    fl = FloorLoop(modelica_slab_spec(), n_parcels=10, parcels_per_cell=2)
    fl.reset(20.0)
    out = np.zeros((len(t), 5))
    out[0] = [20.0, 20.0, 20.0, 0.0, 0.0]
    for k in range(1, len(t)):
        sub = np.linspace(t[k - 1], t[k], 15)
        for a, b in zip(sub[:-1], sub[1:]):
            m = 0.0 if 0.5 * (a + b) < 43200 else 0.167
            step = fl.advance(b - a, m, 25.0, 20.0, 20.0, 20.0)
        t_out = step.T_return if m > 0 else fl.T_outlet
        out[k] = [t_out, fl.T_surface.mean(), fl.T_underside.mean(), step.Q, step.Q_down]
    on = t > 43200 + 1
    theirs = np.column_stack([ref["sla.sta_b.T"] - K0, ref["sla.surf_a.T"] - K0, ref["sla.surf_b.T"] - K0,
                              -ref["sla.surf_a.Q_flow"], -ref["sla.surf_b.Q_flow"]])
    err = np.max(np.abs(out[on] - theirs[on]), axis=0)
    assert err[0] < 0.05  # outlet water [K]
    assert err[1] < 0.05  # floor surface [K]
    assert err[2] < 0.01  # ceiling below [K]
    assert err[3] < 3.0  # heat up [W] (of 152 W)
    assert err[4] < 0.2  # heat down [W] (of 4.8 W)
