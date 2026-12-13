import numpy as np
import pytest

import fancoil as fc

P = fc.dostal2021_fcu()


def paper_inputs(dt):
    """Input scenario of the 2021 paper demo (first 200 s)."""
    t = np.arange(0.0, 200.0 + dt / 2, dt)
    m_w = np.where(t < 50, 100.0, 75.0) / 3600
    v_a = np.interp(t, [160.0, 170.0], [450.0, 250.0]) / 3600
    t_wi = np.where(t < 100, 60.0, 70.0)
    return t, m_w, v_a, t_wi


def test_expm_matches_scipy():
    scipy_linalg = pytest.importorskip("scipy.linalg")
    rng = np.random.default_rng(1)
    for n in (1, 5, 30):
        for scale in (1e-3, 1.0, 50.0):
            a = rng.normal(size=(n, n)) * scale
            ref = scipy_linalg.expm(a)
            assert np.allclose(fc.expm(a), ref, rtol=1e-11, atol=1e-11 * np.abs(ref).max())


def test_ua_models():
    assert P.UA_wb(100 / 3600) == pytest.approx(43.134 * 100**0.29167)
    assert P.UA_wb(0.0) == pytest.approx(43.134 * 3.0**0.29167)  # clamped below 3 kg/h
    for m3h in (250, 300, 450):
        v = m3h / 3600
        assert P.UA_ba(v) == pytest.approx(21896 * v * v - 3132.3 * v + 260.88)  # fit used unchanged


def test_extended_air_ua_is_continuous_and_physical():
    ua = P.UA_ba
    lo, hi = ua.V_lo, ua.V_hi
    assert ua(lo * (1 - 1e-9)) == pytest.approx(ua(lo), rel=1e-6)
    assert ua(hi * (1 + 1e-9)) == pytest.approx(ua(hi), rel=1e-6)
    assert ua(0.0) == pytest.approx(ua.natural) and ua.forced(0.0) == 0.0
    assert ua.high_exponent == pytest.approx(0.596, abs=1e-3)
    # forced part tends to the air capacity rate at low flow
    v = 1.0 / 3600
    assert ua.forced(v) / (P.cv_air * v) == pytest.approx(1.0, abs=0.01)
    # monotone, apart from the published fit's own 0.1 W/K dip between 250 and 257 m3/h
    flows = np.linspace(0, 1200, 2401) / 3600
    vals = np.array([ua(f) for f in flows])
    outside_dip = ~((flows >= lo) & (flows <= 258 / 3600))
    assert np.all(np.diff(vals)[outside_dip[1:]] > 0)
    dip = vals[~outside_dip]
    assert dip[0] - dip.min() < 0.15


@pytest.mark.parametrize("t_wi, t_ai", [(60.0, 30.0), (7.0, 27.0)])
def test_air_outlet_stays_between_inlets(t_wi, t_ai):
    for kgh in (1, 20, 100, 150):
        for m3h in np.linspace(1, 800, 160):
            s = fc.steady_state(P, kgh / 3600, m3h / 3600, t_wi, t_ai)
            frac = (s.T_ao - t_ai) / (t_wi - t_ai)
            assert 0.0 <= frac <= 1.0, (kgh, m3h, frac)
    assert np.isnan(fc.steady_state(P, 100 / 3600, 0.0, t_wi, t_ai).T_ao)


def test_fan_off_gives_free_convection_only():
    coil = fc.ParcelCoil(P, 4)
    coil.reset(30.0)
    t = np.arange(0.0, 600.0, 1.0)
    r = fc.simulate(coil, t, 100 / 3600, 0.0, 60.0, 30.0)
    s = fc.steady_state(P, 100 / 3600, 0.0, 60.0, 30.0)
    assert np.all(np.isnan(r.T_ao))
    assert r.Q[-1] == pytest.approx(s.Q, rel=1e-6)
    assert 0.05 < s.Q / fc.steady_state(P, 100 / 3600, 450 / 3600, 60.0, 30.0).Q < 0.25


@pytest.mark.parametrize("n_parcels", [1, 4, 20])
@pytest.mark.parametrize("flow_kgh,air_m3h", [(100, 450), (20, 300), (150, 250)])
def test_corrected_model_reproduces_exact_steady_state(n_parcels, flow_kgh, air_m3h):
    m, v = flow_kgh / 3600, air_m3h / 3600
    exact = fc.steady_state(P, m, v, 60.0, 25.0)
    coil = fc.ParcelCoil(P, n_parcels=n_parcels, ss_correction=True)
    coil.reset(25.0)
    t = np.arange(0.0, 900.0, 0.7)  # step not synchronised with the parcel transit
    res = fc.simulate(coil, t, m, v, 60.0, 25.0)
    assert res.Q[-1] == pytest.approx(exact.Q, rel=1e-6)
    assert res.T_ao[-1] == pytest.approx(exact.T_ao, abs=1e-6)
    # the last outlet values belong to a parcel still leaving the coil (provisional);
    # look where all water has fully left
    k = np.searchsorted(t, t[-1] - 2 * P.m_water / m)
    assert res.T_wo[k] == pytest.approx(exact.T_wo, abs=1e-6)


def test_uncorrected_model_converges_to_steady_state():
    m, v = 100 / 3600, 450 / 3600
    exact = fc.steady_state(P, m, v, 60.0, 25.0)
    errors = []
    for n in (5, 20, 80):
        coil = fc.ParcelCoil(P, n_parcels=n, ss_correction=False)
        coil.reset(25.0)
        res = fc.simulate(coil, np.arange(0.0, 600.0, 0.25), m, v, 60.0, 25.0)
        errors.append(abs(res.Q[-1] - exact.Q))
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] / exact.Q < 1e-3


@pytest.mark.parametrize("ss_correction", [True, False])
def test_energy_is_conserved(ss_correction):
    rng = np.random.default_rng(7)
    t = np.arange(0.0, 400.0, 0.9)
    n = len(t)
    m_w = np.repeat(rng.uniform(0, 150, n // 20 + 1), 20)[:n] / 3600
    m_w[100:160] = 0.0  # stagnant water
    v_a = np.repeat(rng.uniform(0, 500, n // 25 + 1), 25)[:n] / 3600
    t_wi = np.repeat(rng.uniform(40, 80, n // 15 + 1), 15)[:n]
    t_ai = np.repeat(rng.uniform(10, 30, n // 30 + 1), 30)[:n]
    coil = fc.ParcelCoil(P, n_parcels=12, parcels_per_cell=3, ss_correction=ss_correction)
    coil.reset(20.0)
    res = fc.simulate(coil, t, m_w, v_a, t_wi, t_ai)
    e = res.energy
    balance = (e["stored_end"] - e["stored_start"]) - (e["water_in"] - e["water_out"] - e["to_air"])
    # The exiting parcel's heat capacity shrinks during a segment, so the energy
    # weights are time dependent and the Magnus truncation leaves a tiny residual.
    assert abs(balance) < 1e-6 * e["water_in"]


def test_zero_flow_parcels_stand_still_and_cool_down():
    coil = fc.ParcelCoil(P, n_parcels=10)
    coil.reset(60.0)
    phase = coil.phase
    res = fc.simulate(coil, np.arange(0.0, 3600.0, 10.0), 0.0, 300 / 3600, 60.0, 20.0)
    assert coil.phase == phase
    assert res.exits == []
    assert np.all(np.diff(res.Q[1:]) <= 1e-9)  # monotonic cool-down
    assert np.allclose(coil.T_water[1:], 20.0, atol=0.05)


def test_pure_transport_has_no_numerical_diffusion():
    """With no heat exchange the coil is a pure delay: the inlet step must leave as a step."""
    params = fc.CoilParams(m_water=1.0, C_body=1000.0, UA_wb=fc.ConstantUA(0.0), UA_ba=fc.ConstantUA(0.0))
    m = 0.01  # transit time 100 s
    t = np.arange(0.0, 300.0, 1.0)
    t_wi = np.where(t < 50, 20.0, 60.0)
    coil = fc.ParcelCoil(params, n_parcels=10)
    coil.reset(20.0)
    res = fc.simulate(coil, t, m, 0.1, t_wi, 20.0)
    # water that entered after t=50 leaves after t=150, sharply
    assert np.allclose(res.T_wo[t <= 150], 20.0)
    assert np.allclose(res.T_wo[t >= 151], 60.0)
    fvm = fc.FVMCoil(params, n_cells=10, limiter="upwind")
    fvm.reset(20.0)
    smeared = fc.simulate(fvm, t, m, 0.1, t_wi, 20.0)
    assert smeared.T_wo[t == 130][0] > 25.0  # the Eulerian scheme leaks the front early


def test_parcel_model_tracks_fine_reference_in_paper_scenario():
    t, m_w, v_a, t_wi = paper_inputs(0.1)
    truth_model = fc.FVMCoil(P, n_cells=1000)
    truth_model.reset(30.0)
    truth = fc.simulate(truth_model, t, m_w, v_a, t_wi, 30.0)
    sel = t > 1.0
    for n, tol_q in ((4, 6.0), (20, 1.0)):
        coil = fc.ParcelCoil(P, n_parcels=n)
        coil.reset(30.0)
        res = fc.simulate(coil, t, m_w, v_a, t_wi, 30.0)
        rms_q = np.sqrt(np.mean((res.Q[sel] - truth.Q[sel]) ** 2))
        assert rms_q < tol_q
    coarse_fvm = fc.FVMCoil(P, n_cells=4)
    coarse_fvm.reset(30.0)
    coarse = fc.simulate(coarse_fvm, t, m_w, v_a, t_wi, 30.0)
    assert np.sqrt(np.mean((coarse.Q[sel] - truth.Q[sel]) ** 2)) > 20.0


def test_fvm_reference_steady_state():
    m, v = 100 / 3600, 450 / 3600
    exact = fc.steady_state(P, m, v, 60.0, 25.0)
    model = fc.FVMCoil(P, n_cells=400)
    model.reset(25.0)
    res = fc.simulate(model, np.arange(0.0, 600.0, 1.0), m, v, 60.0, 25.0)
    assert res.Q[-1] == pytest.approx(exact.Q, rel=1e-4)
    assert res.T_wo[-1] == pytest.approx(exact.T_wo, abs=1e-3)


@pytest.mark.parametrize("n_parcels", [2, 4, 20])
@pytest.mark.parametrize("flow_kgh, air_m3h", [(100, 450), (20, 300), (150, 600)])
def test_reset_steady_is_a_fixed_point(n_parcels, flow_kgh, air_m3h):
    m, v = flow_kgh / 3600, air_m3h / 3600
    s = fc.steady_state(P, m, v, 60.0, 22.0)
    coil = fc.ParcelCoil(P, n_parcels)
    coil.reset_steady(m, v, 60.0, 22.0)
    assert coil.heat_rate(v, 22.0) == pytest.approx(s.Q, rel=1e-9)
    z0 = coil.z.copy()
    t = np.arange(0.0, 60.0, 0.37)
    r = fc.simulate(coil, t, m, v, 60.0, 22.0)
    assert np.max(np.abs(r.Q[1:] - s.Q)) < 1e-6 * s.Q
    assert np.max(np.abs(r.T_wo[1:] - s.T_wo)) < 1e-6


def test_reset_steady_without_flow_is_air_temperature():
    coil = fc.ParcelCoil(P, 4)
    coil.reset_steady(0.0, 450 / 3600, 60.0, 22.0)
    assert np.allclose(coil.T_water[1:], 22.0) and np.allclose(coil.T_body, 22.0)
    assert coil.heat_rate(450 / 3600, 22.0) == 0.0


def test_fvm_reset_steady_starts_close_to_steady_state():
    m, v = 100 / 3600, 450 / 3600
    s = fc.steady_state(P, m, v, 60.0, 22.0)
    fvm = fc.FVMCoil(P, 200)
    fvm.reset_steady(m, v, 60.0, 22.0)
    assert fvm.heat_rate(v, 22.0) == pytest.approx(s.Q, rel=1e-9)
    r = fc.simulate(fvm, np.arange(0.0, 30.0, 0.1), m, v, 60.0, 22.0)
    assert np.max(np.abs(r.Q - s.Q)) < 2e-3 * s.Q


def test_cell_averages_integrate_the_profile():
    s = fc.steady_state(P, 50 / 3600, 350 / 3600, 70.0, 20.0)
    edges = np.array([0.0, 0.1, 0.1, 0.45, 1.0])
    tw, tb = s.cell_averages(edges)
    x = np.linspace(0, 1, 200001)
    for (a, b), w in zip(zip(edges[:-1], edges[1:]), tw):
        if b > a:
            sel = (x >= a) & (x <= b)
            y, xs = s.water_profile(x[sel]), x[sel]
            integral = np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(xs))
            assert w == pytest.approx(integral / (b - a), rel=1e-7)
        else:
            assert w == pytest.approx(float(s.water_profile(a)))
    assert np.allclose(tb - 20.0, s.body_ratio * (tw - 20.0))


@pytest.mark.parametrize("scale", [0.1, 0.3, 0.5, 1.0, 2.0, 4.0])
def test_extended_air_ua_stays_monotone_when_scaled(scale):
    raw = P.UA_ba.fit
    fit = fc.PolynomialUA(tuple(scale * c for c in raw.coeffs))
    ua = fc.ExtendedAirUA(fit, P.UA_ba.V_lo, P.UA_ba.V_hi, natural=10.0, cv_air=P.cv_air)
    flows = np.concatenate((np.linspace(0, 249.5, 500), np.linspace(258, 1200, 500))) / 3600
    vals = np.array([ua(f) for f in flows])
    assert np.all(np.diff(vals) > 0)
    assert ua(ua.V_lo * (1 - 1e-9)) == pytest.approx(ua(ua.V_lo), rel=1e-6)
