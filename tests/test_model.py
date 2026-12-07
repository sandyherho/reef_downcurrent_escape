"""Unit tests of the flow, the theory, the divers and the diagnostics."""

import os

import numpy as np
import pytest

from reef_downcurrent_escape import theory as th
from reef_downcurrent_escape.diagnostics import (basin_entropy,
                                                 fit_power_law, survival,
                                                 wilson)
from reef_downcurrent_escape.diver import initial_state, simulate
from reef_downcurrent_escape.flow import (gradients_2d, rk4_tracers,
                                          velocity_2d, vertical_profile)
from reef_downcurrent_escape.manifolds import lobes
from reef_downcurrent_escape.params import (DEEP, GAS, RAPID, SIDE, UP,
                                            Config)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
CFG = Config()


def test_analytic_derivatives_match_finite_differences():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.5, 59.5, 500)
    z = rng.uniform(0.5, 45.0, 500)
    t = rng.uniform(0, 80, 500)
    d = gradients_2d(CFG, x, z, t)
    h = 1e-5
    for k, (dx, dz, dt) in {"x": (h, 0, 0), "z": (0, h, 0),
                            "t": (0, 0, h)}.items():
        up = velocity_2d(CFG, x + dx, z + dz, t + dt)
        dn = velocity_2d(CFG, x - dx, z - dz, t - dt)
        assert np.allclose((up[0] - dn[0]) / (2 * h), d["u_" + k],
                           atol=1e-8)
        assert np.allclose((up[1] - dn[1]) / (2 * h), d["w_" + k],
                           atol=1e-8)


def test_flow_is_divergence_free_and_impermeable():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 60, 2000)
    z = rng.uniform(0, 45, 2000)
    t = rng.uniform(0, 80, 2000)
    d = gradients_2d(CFG, x, z, t)
    assert np.abs(d["u_x"] + d["w_z"]).max() < 1e-14
    zz = np.linspace(0, 30, 50)
    u, _ = velocity_2d(CFG, np.zeros(50), zz, 13.0)
    assert np.abs(u).max() < 1e-12              # wall
    xx = np.linspace(0, 60, 50)
    _, w0 = velocity_2d(CFG, xx, np.zeros(50), 13.0)
    _, w1 = velocity_2d(CFG, xx, np.full(50, CFG.D), 13.0)
    assert np.abs(w0).max() < 1e-12            # surface
    assert np.abs(w1).max() < 1e-12            # cell bottom


def test_vertical_profile_is_twice_differentiable_at_cell_bottom():
    e = 1e-9
    a = vertical_profile(np.array([1 - e]), 0.2)
    b = vertical_profile(np.array([1 + e]), 0.2)
    for fa, fb in zip(a, b):
        assert abs(fa[0] - fb[0]) < 1e-6
    # The reversed horizontal flow below the cells stays below 0.25 U0.
    Z = np.linspace(1, 3, 4001)
    hp = vertical_profile(Z, 0.2)[1]
    assert (-hp / np.pi).max() <= 1.0 + 1e-12
    assert (hp / np.pi).max() < 0.25


def test_melnikov_closed_form_matches_quadrature():
    s0 = np.linspace(0, 3, 13)
    a = th.melnikov(s0, 0.2, 2.4)
    b = th.melnikov_quadrature(s0, 0.2, 2.4)
    assert np.abs(a - b).max() < 1e-10


def test_optimal_pulsation_frequency():
    om = th.optimal_omega()
    assert om / 2 * np.tanh(om / 2) == pytest.approx(1.0)
    f = [w / np.cosh(w / 2) for w in (om - 0.01, om, om + 0.01)]
    assert f[1] > f[0] and f[1] > f[2]


def test_lobe_area_converges_to_melnikov():
    errs = []
    for e in (0.02, 0.06):
        c = CFG.with_(eps=e)
        L = lobes(c)
        mu = th.lobe_area(e, c.omega_hat, c.D)
        errs.append(abs(L["areas"][0] / mu - 1))
    assert errs[0] < 5e-4
    # second-order departure: tripling eps multiplies it by about 9
    assert 5 < errs[1] / errs[0] < 14


def test_tracer_map_preserves_area():
    X, Z = np.meshgrid(np.linspace(8, 52, 5), np.linspace(8, 22, 3))
    h = 1e-5
    xa, za = rk4_tracers(CFG, X - h, Z, 0, CFG.period, 0.25)
    xb, zb = rk4_tracers(CFG, X + h, Z, 0, CFG.period, 0.25)
    xc, zc = rk4_tracers(CFG, X, Z - h, 0, CFG.period, 0.25)
    xd, zd = rk4_tracers(CFG, X, Z + h, 0, CFG.period, 0.25)
    J = ((xb - xa) * (zd - zc) - (xd - xc) * (zb - za)) / (4 * h * h)
    assert np.abs(J - 1).max() < 1e-5


def test_boyle_force_and_stall_depth():
    assert th.net_sinking_force(CFG.z_neutral, CFG.S,
                                CFG.z_neutral) == pytest.approx(0.0)
    zz = np.linspace(0, 60, 61)
    B = th.net_sinking_force(zz, CFG.S, CFG.z_neutral)
    assert np.all(np.diff(B) > 0)              # heavier with depth
    zs = th.stall_depth(CFG.S, CFG.z_neutral, 0.5, CFG.CdA)
    T = 0.5 * 1025.0 * CFG.CdA * 0.5 ** 2
    assert th.net_sinking_force(zs, CFG.S, CFG.z_neutral) == \
        pytest.approx(T)


def test_passive_diver_in_still_water_reaches_terminal_speed():
    c = CFG.with_(U0=0.0, z_max=1e9, gas0=1e9)
    Y = initial_state(c, 20.0, 0.0, 25.0, 0.0)
    r = simulate(c, Y, 0.0, 0, t_max=60.0)
    z = r["final"][2, 0]
    w = r["final"][5, 0]
    B = th.net_sinking_force(z, c.S, c.z_neutral)
    # B still grows slowly with depth, so the balance is quasi-steady.
    assert w == pytest.approx(th.terminal_speed(B, c.CdA), rel=5e-3)


def test_neutral_diver_in_still_water_stays():
    c = CFG.with_(U0=0.0)
    Y = initial_state(c, 20.0, 0.0, c.z_neutral, 0.0)
    r = simulate(c, Y, 0.0, 0, t_max=30.0)
    assert abs(r["final"][2, 0] - c.z_neutral) < 1e-9


def test_outcome_codes():
    # A diver dropped deep in still water sinks past the depth limit.
    c = CFG.with_(U0=0.0)
    r = simulate(c, initial_state(c, 20.0, 0.0, 35.0, 0.0), 0.0, 0)
    assert r["code"][0] == DEEP
    # Swimming along the wall in still water leaves sideways.
    r = simulate(c, initial_state(c, 20.0, 1.0, c.z_neutral, 0.0), 0.0, 3)
    assert r["code"][0] == SIDE
    # Neutral and finning up in still water: a slow, controlled ascent.
    r = simulate(c.with_(z_neutral=15.0, S=2.0),
                 initial_state(c, 20.0, 0.0, 15.0, 0.0), 0.0, 1)
    assert r["code"][0] == UP
    # Very buoyant diver released deep in still water: rapid ascent.
    r = simulate(c.with_(z_neutral=40.0, S=20.0),
                 initial_state(c, 20.0, 0.0, 30.0, 0.0), 0.0, 0)
    assert r["code"][0] == RAPID
    # Tiny gas supply runs out.
    cg = c.with_(gas0=5.0)
    r = simulate(cg, initial_state(cg, 20.0, 0.0, c.z_neutral, 0.0), 0.0,
                 0)
    assert r["code"][0] == GAS


def test_strict_escape_grading():
    from reef_downcurrent_escape.diver import strict_escape
    code = np.array([UP, SIDE, SIDE, UP, DEEP])
    z_exit = np.array([4.9, 15.0, 25.0, 4.9, 41.0])
    gas = np.array([900.0, 900.0, 900.0, 400.0, 900.0])
    rise = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    ok = strict_escape(CFG, code, z_exit, gas, rise)
    assert ok.tolist() == [True, True, False, False, False]
    rise[0] = 3.5
    assert not strict_escape(CFG, code, z_exit, gas, rise)[0]
    # Strict escapes are a subset of escapes in a real run.
    Y = initial_state(CFG, np.full(50, 3.0), np.linspace(-10, 10, 50),
                      np.full(50, 10.0), np.linspace(0, 80, 50))
    r = simulate(CFG, Y, np.linspace(0, 80, 50), 1)
    assert np.all(~r["strict"] | np.isin(r["code"], (UP, SIDE, 3)))


def test_race_model():
    from reef_downcurrent_escape.race import race_number, race_times
    # Still water, neutral at release depth: never deep, leaves sideways.
    c = CFG.with_(U0=0.0)
    Y = initial_state(c, np.full(3, 3.0), np.zeros(3), np.full(3, 12.0),
                      np.zeros(3))
    ts, td = race_times(c, Y, 0.0, 0.8, c.S)
    assert np.all(np.isinf(td))
    assert np.allclose(ts, c.t_react + c.y_out / 0.8, atol=0.3)
    assert np.all(race_number(ts, td) == 0.0)
    # Drag coupling: swimming hard slows the Boyle sinking.
    Y = initial_state(c, np.full(3, 3.0), np.zeros(3), np.full(3, 20.0),
                      np.zeros(3))
    _, td_c = race_times(c, Y, 0.0, 1.2, c.S, t_max=400.0)
    _, td_u = race_times(c, Y, 0.0, 1.2, c.S, coupled=False, t_max=400.0)
    assert np.all(td_c > td_u)
    assert race_number(np.array([np.inf]), np.array([np.inf]))[0] == np.inf


def test_compensator_stays_within_its_volume():
    Y = initial_state(CFG, 3.0, 0.0, 12.0, 0.0)
    r = simulate(CFG, Y, 0.0, 2, record=10)
    tr = r["track"]
    ok = np.isfinite(tr[:, 0, 0])
    amb = 1 + tr[ok, 2, 0] / 10.08
    vol = (CFG.S_bcd0 + tr[ok, 6, 0]) / amb
    assert vol.max() <= CFG.V_bcd_max * (1 + 1e-6)
    assert tr[ok, 6, 0].min() >= -CFG.S_bcd0 - 1e-9


def test_basin_entropy():
    flat = np.zeros((50, 50), int)
    assert basin_entropy(flat)[0] == 0.0
    half = np.zeros((50, 50), int)
    half[:, 25:] = 1
    Sb, Sbb, fb = basin_entropy(half, n=5)
    assert Sb == 0.0 and fb == 0.0              # boundary on box edges
    half[:, 23:] = 1
    Sb, Sbb, fb = basin_entropy(half, n=5)
    p = 2 / 5
    assert Sbb == pytest.approx(-(p * np.log(p) + (1 - p) *
                                  np.log(1 - p)))


def test_power_law_fit_survival_and_wilson():
    d = np.array([0.01, 0.1, 1.0])
    assert fit_power_law(d, 3 * d ** 0.7)[0] == pytest.approx(0.7)
    assert np.allclose(survival([1, 2, 3, 4], [0, 2.5, 4]), [1, 0.5, 0])
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi and hi - lo < 0.2


def test_pep8():
    pycodestyle = pytest.importorskip("pycodestyle")
    style = pycodestyle.StyleGuide(max_line_length=79)
    files = []
    for d in ("reef_downcurrent_escape", "scripts", "tests"):
        for fn in sorted(os.listdir(os.path.join(ROOT, d))):
            if fn.endswith(".py"):
                files.append(os.path.join(ROOT, d, fn))
    assert style.check_files(files).total_errors == 0
