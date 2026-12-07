"""Tests of the delay-stability analysis and of the PD compensator law."""

import numpy as np
import pytest

from reef_downcurrent_escape import stability as st
from reef_downcurrent_escape.diver import initial_state, simulate
from reef_downcurrent_escape.experiments import _hover, _hover_cfg
from reef_downcurrent_escape.params import Config

CFG = Config()
OM = st.vertical_scales(CFG)["omega_B"]


def test_scales_match_boyle_growth_rate():
    v = st.vertical_scales(CFG)
    from reef_downcurrent_escape import theory as th
    assert v["omega_B"] == pytest.approx(
        th.boyle_growth_rate(CFG.z_neutral, CFG.S, CFG.m_eff))
    assert v["tau_c"] == pytest.approx(np.sqrt(2) * v["T_B"])
    Kp, Kd = st.scaled_to_gains(CFG, 1.7, 0.9)
    assert st.gains_to_scaled(CFG, Kp, Kd) == pytest.approx((1.7, 0.9))


def test_hopf_boundary_puts_roots_on_imaginary_axis():
    theta = 0.6
    W, P, D = st.boundary(theta, n=50, wmax=2.0)
    for w, p, d in zip(W[5::10], P[5::10], D[5::10]):
        assert abs(st.char(1j * w, p, d, theta)[0]) < 1e-12
        lam = st.rightmost(p, d, theta, k=8)
        assert np.min(np.abs(lam - 1j * w)) < 1e-8


def test_three_root_solvers_agree():
    for P, D, theta in ((2.0, 1.0, 0.4), (1.5, 0.5, 0.4), (2.0, 0.0, 1.0)):
        lam = st.rightmost(P, D, theta)[0].real
        assert st.semi_discretization_rate(P, D, theta, r=120) == \
            pytest.approx(lam, abs=2e-4)
        t, x = st.integrate_linear(P, D, theta, t_end=40.0)
        assert st.growth_rate_from_series(t, x, 10.0) == \
            pytest.approx(lam, abs=5e-3)


def test_critical_delay_is_root_two():
    assert st.best_gains(1.30, P0=(0.9, 3.0), D0=(0.0, 3.0))[2] < 0
    assert st.best_gains(1.48, P0=(0.9, 3.0), D0=(0.0, 3.0))[2] > 0


def test_speed_only_control_never_stabilizes_undamped_hover():
    for theta in (0.05, 0.4, 1.0):
        best = min(st.spectral_abscissa(P, 0.0, theta)
                   for P in np.linspace(0.1, 30.0, 150))
        assert best > 0


def test_pd_law_with_zero_gains_is_passive():
    cfg = CFG.with_(bcd_law="pd", K_p=0.0, K_d=0.0, t_max=120.0)
    Y0 = initial_state(cfg, np.array([2.0, 5.0]), 0.0,
                       np.array([10.0, 13.0]), 0.0)
    a = simulate(cfg, Y0, 0.0, 2)
    b = simulate(cfg, Y0, 0.0, 0)
    assert np.array_equal(a["code"], b["code"])
    assert np.allclose(a["final"][:6], b["final"][:6])
    assert np.all(a["dS"] == 0)


def test_full_model_matches_linear_rate_for_small_kicks():
    tau, P, D = 1.0, 2.0, 1.0
    lam = st.rightmost(P, D, tau * OM)[0].real * OM
    c = _hover_cfg(CFG, tau, *st.scaled_to_gains(CFG, P, D), T=150.0)
    r = simulate(c, _hover(c, [1e-4]), 0.0, 2, record=1)
    g = st.growth_rate_from_series(r["t_track"], r["track"][:, 5, 0], 20.0)
    assert g == pytest.approx(lam, rel=0.1)
