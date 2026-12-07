"""Tests of the realistic sea and of the diver units."""

import numpy as np
import pytest

from reef_downcurrent_escape import flow
from reef_downcurrent_escape.diver import initial_state, release, simulate
from reef_downcurrent_escape.params import Config

CFG = Config()
REAL = CFG.realistic()


def _points(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.uniform(0.4, 55.0, n), rng.uniform(1.0, 35.0, n),
            rng.uniform(0.0, 300.0, n))


def test_realistic_sea_is_divergence_free():
    x, z, t = _points()
    d = flow.realistic_gradients(REAL, x, z, t, flow.make_sea(REAL, x.size))
    assert np.abs(d["u_x"] + d["w_z"]).max() < 1e-12


def test_realistic_derivatives_match_finite_differences():
    x, z, t = _points(200, 1)
    sea = flow.make_sea(REAL, x.size)
    d = flow.realistic_gradients(REAL, x, z, t, sea)
    h = 1e-5
    for key, (dx, dz, dt) in {"u_x": (h, 0, 0), "u_z": (0, h, 0),
                              "u_t": (0, 0, h), "w_x": (h, 0, 0),
                              "w_z": (0, h, 0), "w_t": (0, 0, h)}.items():
        v = key[0]
        p = flow.realistic_gradients(REAL, x + dx, z + dz, t + dt, sea)[v]
        m = flow.realistic_gradients(REAL, x - dx, z - dz, t - dt, sea)[v]
        assert np.abs((p - m) / (2 * h) - d[key]).max() < 1e-6


def test_boundary_layer_follows_log_law_at_the_wall():
    c = CFG.with_(bl_delta=3.0, bl_z0=0.05)
    x = np.array([0.05, 0.2, 0.8])
    z = np.full(3, 10.0)
    t = np.zeros(3)
    ratio = (flow.realistic_gradients(c, x, z, t, None)["w"]
             / flow.gradients_2d(c, x, z, t)["w"])
    law = np.log1p(x / 0.05) / np.log1p(3.0 / 0.05)
    assert ratio == pytest.approx(law, rel=0.03)
    assert flow.displacement_thickness(c) == pytest.approx(0.68, abs=0.01)


def test_turbulence_has_the_requested_intensity():
    c = CFG.with_(turb_I=0.15)
    x, z, t = _points(4000, 2)
    x = x + 6.0
    sea = flow.make_sea(c, x.size)
    du = flow.realistic_gradients(c, x, z, t, sea)["u"] - \
        flow.gradients_2d(c, x, z, t)["u"]
    assert np.std(du) == pytest.approx(0.15, rel=0.1)


def test_irregular_pulsing_keeps_the_rms_and_stays_bounded():
    c = CFG.with_(pulse_bw=0.2)
    sea = flow.make_sea(c, 200)
    t = np.linspace(0, 2000, 4001)
    a = np.concatenate([flow.pulsation(
        c, t, {k: np.broadcast_to(v[i], t.shape + v.shape[1:])
               for k, v in sea.items()})[0] for i in range(200)])
    assert np.sqrt(np.mean(a ** 2)) == pytest.approx(c.eps / np.sqrt(2),
                                                     rel=0.05)
    assert np.abs(a).max() < flow.A_MAX


def test_sea_is_reproducible_and_off_by_default():
    assert flow.make_sea(CFG, 10) is None
    a, b = flow.make_sea(REAL, 10), flow.make_sea(REAL, 10)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_realistic_divers_run_and_ideal_default_is_unchanged():
    Y0, t0 = release(CFG, 50, np.random.default_rng(3))
    a = simulate(CFG, Y0, t0, 1)
    b = simulate(CFG.with_(sea_seed=99), Y0, t0, 1)
    assert np.array_equal(a["code"], b["code"])
    Yr = initial_state(REAL, Y0[0], Y0[1], Y0[2], t0)
    r = simulate(REAL, Yr, t0, 1)
    assert np.all(np.isfinite(r["final"]))


def test_gas_in_bar():
    assert CFG.to_bar(CFG.gas0) == pytest.approx(100.0)
    assert CFG.to_bar(CFG.gas_strict) == pytest.approx(41.67, abs=0.01)
