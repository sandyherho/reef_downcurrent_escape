"""Experiments: flow structure, diver ensembles, basins, phase diagram.

Every function returns plain arrays so that the results can be cached
with :func:`io.save_cache` and redrawn without rerunning the model.
"""

import numpy as np

from . import theory as th
from .diagnostics import basin_entropy, fit_power_law, uncertainty_fraction
from .diver import initial_state, release, simulate
from .flow import ftle, rk4_tracers, velocity_2d
from .manifolds import lobes
from .params import (BASIN_X, BASIN_Z, GOOD, OUTCOMES, PHASE_PHI,
                     PHASE_S, STRATEGIES, Config)

SEED = 20261203
NO_GAS = 1e-9          # surface liters: switches Boyle feedback off
ROBUST_DT = (0.1, 0.05, 0.025)
ROBUST_SMOOTH = (0.0, 0.02)
ROBUST_STRATEGIES = (1, 2, 3, 5)


# ----------------------------------------------------------------- flow
def flow_structure(cfg=None, nx=600, nz=300, horizon=2.0, verbose=True):
    """Forward and backward FTLE at four phases of the pulsation.

    ``horizon`` is the integration time in pulsation periods.
    """
    cfg = cfg or Config()
    T = horizon * cfg.period
    out = {}
    for j, ph in enumerate((0.0, 0.25, 0.5, 0.75)):
        t0 = ph * cfg.period
        x, z, fw = ftle(cfg, nx, nz, t0, T, dt=0.5)
        _, _, bw = ftle(cfg, nx, nz, t0, -T, dt=0.5)
        out["ftle_fw_%d" % j], out["ftle_bw_%d" % j] = fw, bw
        if verbose:
            print("  FTLE phase %.2f done" % ph, flush=True)
    out["x"], out["z"] = x, z
    out["phases"] = np.array([0.0, 0.25, 0.5, 0.75])
    return out


def residence_times(cfg=None, n=40000, periods=60, gate=1.2, seed=SEED):
    """Time water parcels spend in the wall cell before leaving it.

    Parcels are spread uniformly over the wall cell at phase 0; a parcel
    has left once it is more than ``(gate - 1) D`` beyond the cell
    boundary, i.e. inside the offshore cell.
    """
    cfg = cfg or Config()
    rng = np.random.default_rng(seed)
    D = cfg.D
    x = rng.uniform(0.002, 0.998, n) * D
    z = rng.uniform(0.002, 0.998, n) * D
    t_out = np.full(n, np.inf)
    dt, t = 0.5, 0.0
    steps = int(round(periods * cfg.period / dt))
    for k in range(steps):
        live = np.isinf(t_out)
        if not live.any():
            break
        xl, zl = rk4_tracers(cfg, x[live], z[live], t, t + dt, dt)
        x[live], z[live] = xl, zl
        t += dt
        gone = live.copy()
        gone[live] = xl > gate * D
        t_out[gone] = t
    return dict(t_out=t_out, t_end=t)


EPS_LIST = (0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3)


def lobe_check(cfg=None, eps_list=EPS_LIST):
    """Numerical lobe areas against the Melnikov prediction.

    For each ``eps`` the primary lobe at phase 0 is bounded by the
    numerically computed stable and unstable manifolds (see
    :mod:`manifolds`); its area is compared with
    ``2 eps sech(Om / 2) D^2``. The manifolds of the baseline ``eps``
    are returned for plotting.
    """
    cfg = cfg or Config()
    num, mel = [], []
    for e in eps_list:
        c = cfg.with_(eps=e)
        L = lobes(c)
        num.append(L["areas"][0] if L["areas"].size else np.nan)
        mel.append(th.lobe_area(e, c.omega_hat, c.D))
    out = dict(eps=np.array(eps_list), area_num=np.array(num),
               area_mel=np.array(mel))
    for j, ph in enumerate((0.0, 0.25, 0.5, 0.75)):
        L = lobes(cfg, t0=ph * cfg.period)
        for k in ("ux", "uz", "sx", "sz", "pips"):
            out["%s_%d" % (k, j)] = L[k]
        if L["polys"]:
            out["lobe_x_%d" % j], out["lobe_z_%d" % j] = L["polys"][0]
    return out


# --------------------------------------------------------------- divers
def baseline_ensembles(cfg=None, n=20000, n_track=60, seed=SEED,
                       verbose=True):
    """The six strategies from the same random release.

    Returns, per strategy ``s``, the outcome, exit time, deepest depth
    and remaining gas of ``n`` divers, and the tracks of the first
    ``n_track`` of them (one frame per second). The outcomes of the same
    divers without compressible gas (``code_nb_s``) isolate the effect
    of Boyle's law.
    """
    cfg = cfg or Config()
    rng = np.random.default_rng(seed)
    Y0, t0 = release(cfg, n, rng)
    out = dict(Y0=Y0, t0=t0)
    rec = int(round(1.0 / cfg.dt))
    for s in STRATEGIES:
        r = simulate(cfg, Y0, t0, s)
        rt = simulate(cfg, Y0[:, :n_track], t0[:n_track], s, record=rec)
        out["code_%d" % s] = r["code"]
        out["t_exit_%d" % s] = r["t_exit"]
        out["z_max_%d" % s] = r["z_max"]
        out["gas_%d" % s] = r["gas"]
        out["z_exit_%d" % s] = r["z_exit"]
        out["strict_%d" % s] = r["strict"]
        # The same divers without compressible gas (no Boyle feedback).
        rn = simulate(cfg, Y0, t0, s, S=NO_GAS)
        out["code_nb_%d" % s] = rn["code"]
        out["strict_nb_%d" % s] = rn["strict"]
        out["track_%d" % s] = rt["track"].astype(np.float32)
        out["t_track"] = rt["t_track"]
        if verbose:
            c = np.bincount(r["code"], minlength=len(OUTCOMES)) / n
            print("  %s: " % STRATEGIES[s][0] + ", ".join(
                "%s %.3f" % (OUTCOMES[k], c[k]) for k in OUTCOMES
                if c[k] > 0) + "; strict escape %.3f" % r["strict"].mean(),
                flush=True)
    return out


def basin_grid(cfg, nx, nz):
    """Release grid of the basin maps (plane y = 0)."""
    x = np.linspace(*BASIN_X, nx)
    z = np.linspace(*BASIN_Z, nz)
    return x, z


def basins(cfg=None, nx=500, nz=280, box=5, strategies=None, verbose=True):
    """Outcome of every release point of a grid, per strategy.

    Releases are on the plane ``y = 0`` at pulsation phase 0, with the
    diver moving with the water. ``strategies`` selects a subset.
    """
    cfg = cfg or Config()
    x, z = basin_grid(cfg, nx, nz)
    X, Z = np.meshgrid(x, z)
    out = dict(x=x, z=z)
    for s in (strategies or list(STRATEGIES)):
        Y0 = initial_state(cfg, X.ravel(), 0.0, Z.ravel(), 0.0)
        r = simulate(cfg, Y0, 0.0, s)
        codes = r["code"].reshape(X.shape)
        out["code_%d" % s] = codes.astype(np.int8)
        out["t_exit_%d" % s] = r["t_exit"].reshape(X.shape).astype(
            np.float32)
        Sb, Sbb, fb = basin_entropy(codes, n=box)
        out["Sb_%d" % s], out["Sbb_%d" % s], out["fb_%d" % s] = Sb, Sbb, fb
        if verbose:
            print("  %s: S_b = %.3f, S_bb = %.3f" % (STRATEGIES[s][0], Sb,
                                                     Sbb), flush=True)
    return out


def uncertainty(cfg=None, n=4000, deltas=(0.003, 0.01, 0.03, 0.1, 0.3,
                                          1.0), strategies=None,
                seed=SEED, verbose=True):
    """Uncertainty exponent of the basin boundaries, per strategy.

    Random release points of the basin window are shifted by
    ``+- delta`` (m) in ``x``; ``f(delta)`` is the fraction whose
    outcome changes.
    """
    cfg = cfg or Config()
    rng = np.random.default_rng(seed)
    x = rng.uniform(BASIN_X[0] + 1.0, BASIN_X[1] - 1.0, n)
    z = rng.uniform(*BASIN_Z, n)
    out = dict(deltas=np.array(deltas))
    for s in (strategies or list(STRATEGIES)):
        mid = simulate(cfg, initial_state(cfg, x, 0.0, z, 0.0), 0.0,
                       s)["code"]
        f = []
        for d in deltas:
            lo = simulate(cfg, initial_state(cfg, x - d, 0.0, z, 0.0),
                          0.0, s)["code"]
            hi = simulate(cfg, initial_state(cfg, x + d, 0.0, z, 0.0),
                          0.0, s)["code"]
            f.append(uncertainty_fraction(lo, mid, hi))
        f = np.array(f)
        alpha, _ = fit_power_law(deltas, f)
        out["f_%d" % s], out["alpha_%d" % s] = f, alpha
        if verbose:
            print("  %s: alpha = %.2f" % (STRATEGIES[s][0], alpha),
                  flush=True)
    return out


def phase_diagram(cfg=None, n=500, phis=PHASE_PHI, Ss=PHASE_S, seed=SEED,
                  verbose=True):
    """Outcome probabilities over swimmer and Boyle numbers.

    For every pair (Phi, S) and strategy the same ``n`` releases are
    used, so differences between strategies are not sampling noise.
    """
    cfg = cfg or Config()
    rng = np.random.default_rng(seed)
    Y0, t0 = release(cfg, n, rng)
    nS, nP, nst = len(Ss), len(phis), len(STRATEGIES)
    PH, SS, ST = np.meshgrid(phis, Ss, list(STRATEGIES), indexing="ij")
    m = PH.size
    Y = np.tile(Y0, (1, m))
    t = np.tile(t0, m)
    V = np.repeat(PH.ravel() * cfg.U0, n)
    S = np.repeat(SS.ravel(), n)
    st = np.repeat(ST.ravel(), n)
    r = simulate(cfg, Y, t, st, V_swim=V, S=S)
    code = r["code"].reshape(nP, nS, nst, n)
    out = dict(phis=np.asarray(phis), Ss=np.asarray(Ss),
               code=code.astype(np.int8),
               strict=r["strict"].reshape(nP, nS, nst, n),
               t_exit=r["t_exit"].reshape(nP, nS, nst, n).astype(
                   np.float32))
    if verbose:
        print("  %d divers done" % code.size, flush=True)
    return out


def race_collapse(cfg=None, n=500, phis=PHASE_PHI, Ss=PHASE_S, seed=SEED,
                  verbose=True):
    """Race numbers of the releases of :func:`phase_diagram`.

    For every (Phi, S) the same releases as the phase diagram are used,
    so the race number of each diver can be compared with its outcome
    under strategy S3 in the full model. Returns the race numbers with
    and without the drag coupling of swimming and sinking.
    """
    from .race import race_number, race_times
    cfg = cfg or Config()
    Y0, t0 = release(cfg, n, np.random.default_rng(seed))
    Pi = np.zeros((len(phis), len(Ss), n))
    Pu = np.zeros_like(Pi)
    for i, ph in enumerate(phis):
        for j, S in enumerate(Ss):
            ts, td = race_times(cfg, Y0, t0, ph * cfg.U0, S)
            Pi[i, j] = race_number(ts, td)
            ts, td = race_times(cfg, Y0, t0, ph * cfg.U0, S, coupled=False)
            Pu[i, j] = race_number(ts, td)
        if verbose:
            print("  Phi = %g done" % ph, flush=True)
    return dict(phis=np.asarray(phis), Ss=np.asarray(Ss), Pi=Pi,
                Pi_uncoupled=Pu)


def robustness(dt, w_smooth, cfg=None, n=2000,
               deltas=(0.003, 0.01, 0.03, 0.1, 0.3, 1.0),
               strategies=ROBUST_STRATEGIES, seed=SEED):
    """Uncertainty fraction and exponent for one time step and controller.

    ``w_smooth = 0`` keeps the on/off control rules; a positive value
    replaces them with logistic switches of that width (m s^-1).
    """
    cfg = (cfg or Config()).with_(dt=dt, w_smooth=w_smooth)
    rng = np.random.default_rng(seed)
    x = rng.uniform(BASIN_X[0] + 1.0, BASIN_X[1] - 1.0, n)
    z = rng.uniform(*BASIN_Z, n)
    out = {}
    for s in strategies:
        mid = simulate(cfg, initial_state(cfg, x, 0.0, z, 0.0), 0.0,
                       s)["code"]
        f = []
        for d in deltas:
            lo = simulate(cfg, initial_state(cfg, x - d, 0.0, z, 0.0), 0.0,
                          s)["code"]
            hi = simulate(cfg, initial_state(cfg, x + d, 0.0, z, 0.0), 0.0,
                          s)["code"]
            f.append(uncertainty_fraction(lo, mid, hi))
        out[s] = (np.array(f), fit_power_law(deltas, f)[0])
    return out


DELAYS = (0.1, 1.0, 2.0, 3.0, 5.0, 8.0)
REACTS = (0.0, 2.5, 5.0, 10.0, 15.0, 20.0)


def delay_sweep(cfg=None, n=4000, n_alpha=1500, w_smooth=0.02,
                delays=DELAYS, seed=SEED, verbose=True):
    """Outcomes and uncertainty exponents against the control delay.

    The control delay ``t_delay`` is the age of the vertical velocity
    that the feedback strategies (S1, S2, S5) act on. Outcomes use ``n``
    random releases on the wall face; uncertainty exponents use
    ``n_alpha`` release points of the basin window and smooth control
    rules of width ``w_smooth``, so that the discrete switching plays no
    part.
    """
    cfg = cfg or Config()
    Y0, t0 = release(cfg, n, np.random.default_rng(seed))
    deltas = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
    out = dict(delays=np.array(delays), deltas=np.array(deltas))
    for i, d in enumerate(delays):
        c = cfg.with_(t_delay=d)
        for s in (1, 2, 5):
            r = simulate(c, Y0, t0, s)
            out["P_%d_%d" % (s, i)] = np.bincount(
                r["code"], minlength=len(OUTCOMES)) / n
            out["Pstrict_%d_%d" % (s, i)] = r["strict"].mean()
        rb = robustness(cfg.dt, w_smooth, cfg=c, n=n_alpha, deltas=deltas,
                        strategies=(1, 2), seed=seed)
        for s, (f, a) in rb.items():
            out["f_%d_%d" % (s, i)], out["alpha_%d_%d" % (s, i)] = f, a
        if verbose:
            print("  t_delay = %g s: P_escape S1 %.3f, S2 %.3f, S5 %.3f; "
                  "alpha S1 %.2f, S2 %.2f" % (
                      d, out["P_1_%d" % i][list(GOOD)].sum(),
                      out["P_2_%d" % i][list(GOOD)].sum(),
                      out["P_5_%d" % i][list(GOOD)].sum(),
                      out["alpha_1_%d" % i], out["alpha_2_%d" % i]),
                  flush=True)
    return out


def react_sweep(cfg=None, n=4000, n_race=500, reacts=REACTS, seed=SEED,
                verbose=True):
    """Outcomes and race-rule accuracy against the reaction time.

    The reaction time ``t_react`` is the time between release and the
    start of any strategy. For the race model, the releases of the
    phase diagram at the baseline swimmer number and gas volume are
    used, and the full model (S3) is rerun at each reaction time.
    """
    from .race import race_number, race_times
    cfg = cfg or Config()
    Y0, t0 = release(cfg, n, np.random.default_rng(seed))
    Yr, tr = release(cfg, n_race, np.random.default_rng(seed))
    out = dict(reacts=np.array(reacts))
    for i, tr_ in enumerate(reacts):
        c = cfg.with_(t_react=tr_)
        for s in STRATEGIES:
            r = simulate(c, Y0, t0, s)
            out["P_%d_%d" % (s, i)] = np.bincount(
                r["code"], minlength=len(OUTCOMES)) / n
            out["Pstrict_%d_%d" % (s, i)] = r["strict"].mean()
        full = np.isin(simulate(c, Yr, tr, 3)["code"], GOOD)
        ts, td = race_times(c, Yr, tr, c.V_swim, c.S)
        Pi = race_number(ts, td)
        out["race_acc_%d" % i] = np.mean((Pi < 1) == full)
        out["race_pred_%d" % i] = np.mean(Pi < 1)
        out["race_full_%d" % i] = full.mean()
        if verbose:
            print("  t_react = %g s: P_escape S3 %.3f, S5 %.3f, S1 %.3f; "
                  "race accuracy %.3f" % (
                      tr_, out["P_3_%d" % i][list(GOOD)].sum(),
                      out["P_5_%d" % i][list(GOOD)].sum(),
                      out["P_1_%d" % i][list(GOOD)].sum(),
                      out["race_acc_%d" % i]), flush=True)
    return out


# ---------------------------------------------------------- verification
def verification(cfg=None, verbose=True):
    """Convergence and consistency checks.

    * order of accuracy of the diver integrator (RK4) for a passive and
      a finning diver, against a step 16 times smaller;
    * outcome probabilities against the time step;
    * area preservation of the tracer map (the flow is divergence-free).
    """
    cfg = cfg or Config()
    out = {}
    # Integrator order: no exits, 40 s, release away from wall/surface.
    free = cfg.with_(z_max=1e9, z_safe=-1e9, y_out=1e9, dz_rapid=1e9,
                     gas0=1e9)
    rng = np.random.default_rng(SEED)
    n = 200
    x0 = rng.uniform(6, 24, n)
    z0 = rng.uniform(10, 20, n)
    y0 = rng.uniform(-5, 5, n)
    t0 = rng.uniform(0, cfg.period, n)
    dts = np.array([1.0, 0.5, 0.25, 0.125, 0.0625])
    for s in (0, 3):
        r = simulate(free.with_(dt=1 / 128), initial_state(
            free, x0, y0, z0, t0), t0, s, t_max=40.0, record=1)
        ref = r["final"]
        # Wall contact and the surface are not smooth; keep divers that
        # stay inside the cells.
        tr = r["track"]
        ok = ((np.nanmin(tr[:, 0], axis=0) > 1.0)
              & (np.nanmax(tr[:, 0], axis=0) < 2 * cfg.D - 1.0)
              & (np.nanmin(tr[:, 2], axis=0) > 1.0)
              & (np.nanmax(tr[:, 2], axis=0) < cfg.D - 1.0))
        errs = []
        for d in dts:
            fin = simulate(free.with_(dt=d), initial_state(
                free, x0, y0, z0, t0), t0, s, t_max=40.0)["final"]
            errs.append(np.abs(fin[:3, ok] - ref[:3, ok]).max())
        out["n_smooth_%d" % s] = ok.sum()
        out["dts"], out["err_%d" % s] = dts, np.array(errs)
        if verbose:
            print("  integrator S%d: %s" % (s, " ".join(
                "%.1e" % e for e in errs)), flush=True)
    # Outcome probabilities against dt.
    Y0, tt = release(cfg, 6000, np.random.default_rng(SEED + 1))
    dts_p = np.array([0.2, 0.1, 0.05])
    P = np.zeros((len(dts_p), len(STRATEGIES), len(OUTCOMES)))
    Ps = np.zeros((len(dts_p), len(STRATEGIES)))
    for i, d in enumerate(dts_p):
        for s in STRATEGIES:
            r = simulate(cfg.with_(dt=d), Y0, tt, s)
            c = r["code"]
            P[i, s] = np.bincount(c, minlength=len(OUTCOMES)) / c.size
            Ps[i, s] = r["strict"].mean()
    out["dts_p"], out["P_dt"], out["Pstrict_dt"] = dts_p, P, Ps
    # Area preservation: Jacobian of the tracer map over one period.
    xs = np.linspace(6, 54, 9)
    zs = np.linspace(6, 24, 7)
    X, Z = np.meshgrid(xs, zs)
    h = 1e-5
    dets = []
    for d in (2.0, 1.0, 0.5, 0.25):
        xa, za = rk4_tracers(cfg, X - h, Z, 0, cfg.period, d)
        xb, zb = rk4_tracers(cfg, X + h, Z, 0, cfg.period, d)
        xc, zc = rk4_tracers(cfg, X, Z - h, 0, cfg.period, d)
        xd, zd = rk4_tracers(cfg, X, Z + h, 0, cfg.period, d)
        J = ((xb - xa) * (zd - zc) - (xd - xc) * (zb - za)) / (4 * h * h)
        dets.append(np.abs(J - 1).max())
    out["dts_area"], out["det_err"] = np.array([2.0, 1.0, 0.5, 0.25]), \
        np.array(dets)
    # Melnikov: closed form against quadrature.
    s0 = np.linspace(0, 2 * np.pi / cfg.omega_hat, 41)
    out["mel_s0"] = s0
    out["mel_exact"] = th.melnikov(s0, cfg.eps, cfg.omega_hat)
    out["mel_quad"] = th.melnikov_quadrature(s0, cfg.eps, cfg.omega_hat)
    # Divergence of the flow at random points.
    rng = np.random.default_rng(SEED + 2)
    xr, zr, tr = (rng.uniform(0, 2 * cfg.D, 5000),
                  rng.uniform(0, cfg.D, 5000),
                  rng.uniform(0, cfg.period, 5000))
    hh = 1e-5
    du = (velocity_2d(cfg, xr + hh, zr, tr)[0]
          - velocity_2d(cfg, xr - hh, zr, tr)[0]) / (2 * hh)
    dw = (velocity_2d(cfg, xr, zr + hh, tr)[1]
          - velocity_2d(cfg, xr, zr - hh, tr)[1]) / (2 * hh)
    out["div_max"] = np.abs(du + dw).max()
    return out


# ------------------------------------------------- delayed depth control
STAB_TAUS = (1.0, 3.0, 6.0, 9.0)
HOVER_LIMITS = dict(z_max=1e3, z_safe=-1e3, dz_rapid=1e3, V_bcd_max=1e3,
                    S_bcd0=1e3)


def _hover_cfg(cfg, tau, K_p=0.0, K_d=0.0, law="pd", dt=0.05, T=600.0,
               limits=True):
    """Still water, strategy starts at once, optional loose limits."""
    c = cfg.with_(U0=0.0, t_react=0.0, t_delay=tau, bcd_law=law,
                  K_p=K_p, K_d=K_d, dt=dt, t_max=T)
    return c.with_(**HOVER_LIMITS) if limits else c


def _hover(cfg, z0, x0=20.0):
    """Divers at rest ``z0`` meters below the neutral depth."""
    z0 = np.atleast_1d(np.asarray(z0, float))
    Y0 = initial_state(cfg, np.full(z0.size, x0), 0.0,
                       cfg.z_neutral + z0, 0.0)
    return Y0


def _early_rate(t, w, amp_hi, t_lo):
    """Growth rate of the envelope of ``w`` while it stays below amp_hi."""
    from .stability import growth_rate_from_series
    ok = np.isfinite(w)
    t, w = t[ok], w[ok]
    big = np.abs(w) > amp_hi
    t_hi = t[np.argmax(big)] if big.any() else t[-1]
    t_lo = min(t_lo, 0.3 * t_hi)
    sel = t <= t_hi
    return growth_rate_from_series(t[sel], w[sel], t_lo)


def stability_analysis(cfg=None, taus=STAB_TAUS, n_grid=201, gmax=4.0,
                       chart_max=5.0, verbose=True):
    """Linear stability of delayed PD buoyancy control (Fig. 9).

    Stability charts of the spectral abscissa over the scaled gains,
    the area of the stable region against the delay (from the
    D-subdivision boundary and from the charts), the fastest decay
    attainable, proportional-only control, and agreement of the three
    root solvers.
    """
    from . import stability as st
    cfg = cfg or Config()
    v = st.vertical_scales(cfg)
    om = v["omega_B"]
    Ps = np.linspace(0.0, chart_max, n_grid)
    Ds = np.linspace(0.0, chart_max, n_grid)
    out = dict(Ps=Ps, Ds=Ds, taus=np.array(taus), omega_B=om,
               kappa=v["kappa"], beta=v["beta"], m_eff=v["m_eff"],
               tau_c=v["tau_c"])
    for i, tau in enumerate(taus):
        th_ = tau * om
        out["chart_%d" % i] = st.stability_chart(th_, Ps, Ds, N=16) * om
        W, P, D = st.boundary(th_, n=40000, wmax=3 * np.pi / th_)
        out["bW_%d" % i], out["bP_%d" % i], out["bD_%d" % i] = W, P, D
        if verbose:
            print("  chart tau = %g s done" % tau, flush=True)

    # Stable area against the delay: D-subdivision polygon and grid count
    tgrid = np.linspace(0.25, 12.0, 48)
    area_poly, area_grid, best = [], [], []
    Pc = np.linspace(0.0, gmax, 81)  # area box [0, gmax]^2
    Dc = np.linspace(0.0, gmax, 81)
    cell = (Pc[1] - Pc[0]) * (Dc[1] - Dc[0])
    for tau in tgrid:
        th_ = tau * om
        area_poly.append(st.stable_area(th_, (0.0, gmax, 0.0, gmax)))
        ch = st.stability_chart(th_, Pc, Dc, N=16)
        area_grid.append((ch < 0).sum() * cell)
        P_, D_, a_ = st.best_gains(th_, P0=(0.9, 3.0), D0=(0.0, 3.0))
        best.append((P_, D_, a_ * om, *st.scaled_to_gains(cfg, P_, D_)))
    out["t_area"] = tgrid
    out["area_poly"] = np.array(area_poly)
    out["area_grid"] = np.array(area_grid)
    out["best"] = np.array(best)            # P, D, rate (s^-1), K_p, K_d
    if verbose:
        print("  stable area done", flush=True)

    # Proportional-only control (D = 0): best spectral abscissa
    gs = (0.0, 0.1, 0.3)
    p_only = np.array([[min(st.spectral_abscissa(P, 0.0, tau * om, g)
                            for P in np.linspace(0.2, 20.0, 200)) * om
                        for tau in tgrid] for g in gs])
    out["p_only"], out["p_only_g"] = p_only, np.array(gs)

    # Agreement of the root solvers on random gains
    rng = np.random.default_rng(SEED)
    rows = []
    for tau in (1.0, 3.0, 9.0):
        th_ = tau * om
        for P, D in rng.uniform(0.0, 3.0, (40, 2)):
            lam = st.rightmost(P, D, th_)[0]
            sd = st.semi_discretization_rate(P, D, th_, r=80)
            t, x = st.integrate_linear(P, D, th_, t_end=40.0)
            di = st.growth_rate_from_series(t, x, 10.0)
            res = abs(st.char(lam, P, D, th_)[0])
            rows.append((tau, P, D, lam.real * om, sd * om, di * om, res))
    out["solvers"] = np.array(rows)
    ref = st.rightmost(1.5, 1.0, 3.0 * om, N=48)[0]
    Ns = (4, 6, 8, 10, 12, 16, 24, 32)
    conv = [np.min(np.abs(st.rightmost(1.5, 1.0, 3.0 * om, N=N, k=6,
                                       refine=False) - ref)) for N in Ns]
    out["conv_N"] = np.array(Ns)
    out["conv_err"] = np.array(conv)
    if verbose:
        print("  solver checks done", flush=True)
    return out


def hopf_amplitude(cfg, P, D, theta):
    """Porpoising amplitude by harmonic balance of quadratic drag.

    Quadratic drag on ``zeta = A sin(W omega_B t)`` acts to first
    harmonic as linear damping ``c = (4 / 3 pi) rho CdA A W omega_B``.
    The limit cycle sits where this damping puts the root pair on the
    imaginary axis: ``g*`` solves ``abscissa(P, D, theta, g*) = 0`` and
    ``A = 3 pi g* m_eff / (2 rho CdA W)`` (m). Returns ``(A, period)``;
    ``A = 0`` if the hover is linearly stable.
    """
    from scipy.optimize import brentq
    from . import stability as st
    from .params import RHO
    if st.spectral_abscissa(P, D, theta) < 0:
        return 0.0, np.nan

    def f(g):
        return st.spectral_abscissa(P, D, theta, g)

    hi = 0.5
    while f(hi) > 0 and hi < 1e3:
        hi *= 2
    g_s = brentq(f, 0.0, hi, xtol=1e-10)
    W = abs(st.rightmost(P, D, theta, g_s)[0].imag)
    v = st.vertical_scales(cfg)
    A = 3 * np.pi * g_s * v["m_eff"] / (2 * RHO * cfg.CdA * W)
    return A, 2 * np.pi / (W * v["omega_B"])


def nonlinear_hover(cfg=None, tau=3.0, verbose=True):
    """Full diver model in still water under delayed compensator laws.

    * growth rates of 0.1 mm kicks against linear theory, fitted while
      the vertical speed stays below 5 mm/s (drag below 3% of the
      Boyle force);
    * porpoising amplitude across the Hopf boundary against harmonic
      balance;
    * depth records after a 0.5 m kick under a stable PD law, a PD law
      beyond the Hopf boundary and the threshold rule of S2;
    * largest kick the PD law and the threshold rule recover from, with
      the usual depth, ascent-rate and gas limits.
    """
    from . import stability as st
    cfg = cfg or Config()
    v = st.vertical_scales(cfg)
    om = v["omega_B"]
    out = {}

    # small kicks: linear against nonlinear growth rates
    rng = np.random.default_rng(SEED + 1)
    rows = []
    for tau_ in (1.0, 3.0, 6.0, 9.0):
        th_ = tau_ * om
        for P, D in rng.uniform(0.5, 3.0, (8, 2)):
            lam = st.rightmost(P, D, th_)[0].real * om
            T = float(np.clip(6 / max(abs(lam), 1e-3) + 4 * tau_, 120, 900))
            c = _hover_cfg(cfg, tau_, *st.scaled_to_gains(cfg, P, D), T=T)
            r = simulate(c, _hover(c, [1e-4]), 0.0, 2, record=1)
            w = r["track"][:, 5, 0]
            g = _early_rate(r["t_track"], w, 5e-3, 2 * tau_ + 10)
            rows.append((tau_, P, D, lam, g))
    out["kick_rates"] = np.array(rows)
    if verbose:
        print("  small-kick rates done", flush=True)

    # porpoising amplitude across the Hopf boundary (D fixed)
    th_ = tau * om
    D_line = th_ + 0.3
    W, Pb, Db = st.boundary(th_, n=20000, wmax=np.pi / th_)
    Ps = np.linspace(1.05, 3.2, 18)
    amp_sim, amp_hb, per_sim, per_hb = [], [], [], []
    for P in Ps:
        A, Tp = hopf_amplitude(cfg, P, D_line, th_)
        c = _hover_cfg(cfg, tau, *st.scaled_to_gains(cfg, P, D_line),
                       T=1500.0)
        r = simulate(c, _hover(c, [0.5]), 0.0, 2, record=2)
        z = r["track"][:, 2, 0]
        t = r["t_track"]
        late = t > 900
        amp_sim.append(0.5 * (np.nanmax(z[late]) - np.nanmin(z[late])))
        zz = z[late] - np.nanmean(z[late])
        up = np.where((zz[:-1] < 0) & (zz[1:] >= 0))[0]
        per_sim.append(np.mean(np.diff(t[late][up])) if up.size > 2
                       else np.nan)
        amp_hb.append(A)
        per_hb.append(Tp)
    out.update(hopf_P=Ps, hopf_D=D_line, amp_sim=np.array(amp_sim),
               amp_hb=np.array(amp_hb), per_sim=np.array(per_sim),
               per_hb=np.array(per_hb))
    if verbose:
        print("  porpoising amplitudes done", flush=True)

    # depth records after a 0.5 m kick: stable PD, porpoising PD, and
    # the threshold rule of S2
    P_b, D_b = st.best_gains(th_, P0=(0.9, 3.0), D0=(0.0, 3.0))[:2]
    laws = dict(pd_best=("pd", P_b, D_b), pd_hopf=("pd", 2.5, D_line),
                threshold=("threshold", 0.0, 0.0))
    for name, (law, P, D) in laws.items():
        c = _hover_cfg(cfg, tau, *st.scaled_to_gains(cfg, P, D), law=law,
                       T=900.0)
        r = simulate(c, _hover(c, [0.5]), 0.0, 2, record=20)
        out["trace_z_" + name] = r["track"][:, 2, 0]
        out["trace_dS_" + name] = r["track"][:, 6, 0]
        out["trace_t"] = r["t_track"]
        out["trace_code_" + name] = r["code"][0]
        out["trace_texit_" + name] = r["t_exit"][0]
    out["trace_gains"] = np.array([[P_b, D_b], [2.5, D_line], [0, 0]])

    # largest recoverable kick, usual limits, 600 s
    kicks = np.r_[-np.geomspace(0.25, 6.0, 10)[::-1],
                  np.geomspace(0.25, 24.0, 14)]
    laws = dict(pd=st.scaled_to_gains(cfg, P_b, D_b), threshold=(0, 0))
    for name, (Kp, Kd) in laws.items():
        c = _hover_cfg(cfg, tau, Kp, Kd, law=name, dt=0.1, limits=False)
        r = simulate(c, _hover(c, kicks), 0.0, 2)
        w_end = np.abs(r["final"][5])
        ok = (r["code"] == 0) & (w_end < 0.02)
        out["kick_code_" + name] = r["code"]
        out["kick_ok_" + name] = ok
        out["kick_zend_" + name] = r["final"][2]
    out.update(kicks=kicks, best_P=P_b, best_D=D_b)
    if verbose:
        print("  kick tolerance done", flush=True)
    return out


def pd_downcurrent(cfg=None, n=2000, n_g=9, tau=3.0, seed=SEED,
                   verbose=True):
    """Outcomes in the downcurrent with the PD compensator law (Fig. 9).

    A grid of scaled gains (P, D) for S2 and S5, with the threshold rule
    as reference.
    """
    from . import stability as st
    cfg = (cfg or Config()).with_(t_delay=tau)
    Y0, t0 = release(cfg, n, np.random.default_rng(seed))
    Ps = np.linspace(0.0, 4.0, n_g)
    Ds = np.linspace(0.0, 4.0, n_g)
    out = dict(Ps=Ps, Ds=Ds)
    for s in (2, 5):
        P_all = np.zeros((n_g, n_g, len(OUTCOMES)))
        strict = np.zeros((n_g, n_g))
        for i, D in enumerate(Ds):
            for j, P in enumerate(Ps):
                Kp, Kd = st.scaled_to_gains(cfg, P, D)
                r = simulate(cfg.with_(bcd_law="pd", K_p=Kp, K_d=Kd), Y0,
                             t0, s)
                P_all[i, j] = np.bincount(r["code"],
                                          minlength=len(OUTCOMES)) / n
                strict[i, j] = r["strict"].mean()
        r = simulate(cfg, Y0, t0, s)
        out["P_%d" % s], out["strict_%d" % s] = P_all, strict
        out["P_thr_%d" % s] = np.bincount(r["code"],
                                          minlength=len(OUTCOMES)) / n
        out["strict_thr_%d" % s] = r["strict"].mean()
        if verbose:
            print("  PD map S%d done" % s, flush=True)
    return out


# ------------------------------------------------- transient-chaos metrics
def _reversals(cfg, r):
    """Number of sign changes of the vertical velocity after t_react."""
    w = r["track"][:, 5, :]
    t = r["t_track"]
    out = np.zeros(w.shape[1], int)
    for i in range(w.shape[1]):
        ww = w[(t > cfg.t_react) & np.isfinite(w[:, i]), i]
        ww = ww[np.abs(ww) > 1e-6]
        out[i] = np.sum(np.sign(ww[1:]) != np.sign(ww[:-1]))
    return out


def chaos_metrics(cfg=None, n=2000, w_smooth=0.02, seed=SEED,
                  strategies=ROBUST_STRATEGIES, d0=1e-6, hi=1e-2,
                  deltas=(0.03, 0.1, 0.3), verbose=True):
    """Lyapunov exponents, escape rates and the layering of the basins.

    Uses the release points and smooth control rules of the uncertainty
    exponents (``robustness``), so that ``alpha`` can be compared with
    ``kappa / lambda`` (the Kantz-Grassberger relation of a hyperbolic
    chaotic saddle in a plane).

    * ``lam``: finite-time Lyapunov exponent of each diver,
      ``ln(d(t*) / d0) / t*``, from a twin displaced by ``d0`` offshore,
      with ``t*`` the exit time or the time ``d`` first exceeds ``hi``;
    * ``kappa``: escape rate fitted to the survival function of exit
      times between its median and 95th percentile (undefined when
      these lie less than 10 s apart);
    * reversal layering: for releases shifted by ``delta``, the fraction
      of pairs with different outcomes whose numbers of vertical
      reversals (sign changes of the vertical velocity) also differ,
      and the same fraction for pairs with equal outcomes.
    """
    from .diagnostics import escape_rate
    cfg = (cfg or Config()).with_(w_smooth=w_smooth)
    rng = np.random.default_rng(seed)
    x = rng.uniform(BASIN_X[0] + 1.0, BASIN_X[1] - 1.0, n)
    z = rng.uniform(*BASIN_Z, n)
    rec = max(1, int(round(1.0 / cfg.dt)))
    out = dict(strategies=np.array(strategies), deltas=np.array(deltas))
    for s in strategies:
        a = simulate(cfg, initial_state(cfg, x, 0.0, z, 0.0), 0.0, s,
                     record=rec)
        b = simulate(cfg, initial_state(cfg, x + d0, 0.0, z, 0.0), 0.0, s,
                     record=rec)
        t = a["t_track"]
        sep = np.sqrt(((a["track"][:, :3] - b["track"][:, :3]) ** 2).sum(1))
        lam = np.full(n, np.nan)
        for i in range(n):
            d = sep[:, i]
            k = np.where(np.isfinite(d) & (t > 0))[0]
            if k.size < 3:
                continue
            big = np.where(d[k] > hi)[0]
            kk = k[big[0]] if big.size else k[-1]
            lam[i] = np.log(max(d[kk], 1e-300) / d0) / t[kk]
        tex = a["t_exit"]
        q = np.quantile(tex, [0.5, 0.95])
        # no exponential tail if the exits bunch within 10 s
        kap = escape_rate(tex, q[0], q[1]) if q[1] - q[0] > 10 else np.nan
        long_ = tex >= q[0]
        rv = _reversals(cfg, a)
        lay = []
        for dl in deltas:
            c = simulate(cfg, initial_state(cfg, x + dl, 0.0, z, 0.0), 0.0,
                         s, record=rec)
            rc = _reversals(cfg, c)
            diff = c["code"] != a["code"]
            lay.append((diff.sum(),
                        np.mean(rv[diff] != rc[diff]) if diff.any()
                        else np.nan,
                        np.mean(rv[~diff] != rc[~diff])))
        out.update({"lam_%d" % s: lam, "lam_long_%d" % s:
                    np.nanmean(lam[long_]), "kappa_%d" % s: kap,
                    "window_%d" % s: q, "t_exit_%d" % s: tex,
                    "code_%d" % s: a["code"], "rev_%d" % s: rv,
                    "layer_%d" % s: np.array(lay)})
        if verbose:
            print("  S%d: lambda median %.4f, long-lived %.4f s^-1; kappa "
                  "%.4f s^-1; layering %s" % (
                      s, np.nanmedian(lam), out["lam_long_%d" % s], kap,
                      np.array(lay)[:, 1].round(2)), flush=True)
    return out


def water_chaos(cfg=None, n=4000, periods=40, d0=1e-7, seed=SEED):
    """Escape rate and Lyapunov exponent of the water's chaotic saddle.

    Parcels start uniformly in the wall cell at phase 0 with a twin
    displaced by ``d0``. ``kappa`` is fitted to the survival of parcels
    in the cell between 2 and 20 periods; ``lambda`` is the mean growth
    rate of twin separations, renormalized each period, along parcels
    that are still in the cell after ``periods`` periods or until they
    leave.
    """
    from .diagnostics import escape_rate
    cfg = cfg or Config()
    rng = np.random.default_rng(seed)
    D = cfg.D
    x = rng.uniform(0.002, 0.998, n) * D
    z = rng.uniform(0.002, 0.998, n) * D
    ang = rng.uniform(0, 2 * np.pi, n)
    xb, zb = x + d0 * np.cos(ang), z + d0 * np.sin(ang)
    T = cfg.period
    inside = np.ones(n, bool)
    t_out = np.full(n, np.inf)
    logs = np.zeros(n)
    nper = np.zeros(n)
    for k in range(periods):
        t0 = k * T
        xa, za = rk4_tracers(cfg, x, z, t0, t0 + T, 0.5)
        xc, zc = rk4_tracers(cfg, xb, zb, t0, t0 + T, 0.5)
        d = np.hypot(xc - xa, zc - za)
        left = inside & (xa > 1.2 * D)
        t_out[left] = (k + 1) * T
        stay = inside & ~left
        logs[stay] += np.log(d[stay] / d0)
        nper[stay] += 1
        inside = stay
        x, z = xa, za
        xb = xa + d0 * (xc - xa) / d
        zb = za + d0 * (zc - za) / d
    kap = escape_rate(t_out[np.isfinite(t_out)], 2 * T, 20 * T)
    long_ = nper >= 5
    lam_saddle = logs[long_ & ~inside].sum() / (nper[long_ & ~inside].sum()
                                                * T)
    lam_trapped = logs[inside].sum() / (nper[inside].sum() * T)
    return dict(t_out=t_out, kappa=kap, lam_saddle=lam_saddle,
                lam_trapped=lam_trapped, trapped=inside.mean(),
                period=T)


# ------------------------------------------------------ realistic sea
LADDER = ("ideal", "wall", "pulse", "turb", "all")
TURB_LEVELS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)
INFO_STRATEGIES = (1, 2, 3, 5)


def ladder_cfg(cfg, name):
    """Configuration of one rung of the realism ladder."""
    from .params import REALISTIC
    R = REALISTIC
    return {"ideal": cfg,
            "wall": cfg.with_(bl_delta=R["bl_delta"], bl_z0=R["bl_z0"]),
            "pulse": cfg.with_(pulse_bw=R["pulse_bw"]),
            "turb": cfg.with_(turb_I=R["turb_I"]),
            "all": cfg.realistic()}[name]


def _summary(cfg, r):
    """Outcome fractions and diver-facing statistics of one ensemble."""
    n = r["code"].size
    esc = np.isin(r["code"], GOOD)
    used = cfg.to_bar(cfg.gas0 - r["gas"])
    return dict(P=np.bincount(r["code"], minlength=len(OUTCOMES)) / n,
                strict=r["strict"].mean(),
                z_exit=np.median(r["z_exit"][esc]) if esc.any() else np.nan,
                t_exit=np.median(r["t_exit"][esc]) if esc.any() else np.nan,
                z_max=np.median(r["z_max"]),
                bar_used=np.quantile(used, [0.5, 0.9]))


def realism_ladder(cfg=None, n=4000, seed=SEED, verbose=True):
    """Every strategy in the idealized and the realistic seas (Fig. 12).

    Rungs: idealized flow, reef boundary layer only, irregular pulsing
    only, turbulence only, and all three together. The same releases
    are used throughout.
    """
    cfg = cfg or Config()
    Y0, t0 = release(cfg, n, np.random.default_rng(seed))
    out = dict(rungs=np.array(LADDER))
    for name in LADDER:
        c = ladder_cfg(cfg, name)
        Yc = initial_state(c, Y0[0], Y0[1], Y0[2], t0)
        for s in STRATEGIES:
            sm = _summary(c, simulate(c, Yc, t0, s))
            for k, v in sm.items():
                out["%s_%s_%d" % (k, name, s)] = v
        if verbose:
            print("  rung %s done" % name, flush=True)
    return out


def field_card(cfg=None, n=4000, reacts=(0.0, 5.0, 10.0), seed=SEED,
               verbose=True):
    """Diver-facing numbers in the realistic sea, against hesitation."""
    cfg = (cfg or Config()).realistic()
    Y0, t0 = release(cfg, n, np.random.default_rng(seed))
    out = dict(reacts=np.array(reacts))
    for i, tr in enumerate(reacts):
        c = cfg.with_(t_react=tr)
        for s in STRATEGIES:
            sm = _summary(c, simulate(c, Y0, t0, s))
            for k, v in sm.items():
                out["%s_%d_%d" % (k, i, s)] = v
        if verbose:
            print("  reaction %g s done" % tr, flush=True)
    return out


def race_realistic(cfg=None, n=500, phis=PHASE_PHI, Ss=PHASE_S, seed=SEED,
                   verbose=True):
    """Outcomes of S3 in the realistic sea for the race-number releases.

    The race numbers themselves come from the idealized mean flow
    (:func:`race_collapse`), so the comparison asks whether a rule
    computed without turbulence, roughness or irregular pulsing still
    predicts the sideways exit.
    """
    cfg = (cfg or Config()).realistic()
    Y0, t0 = release(cfg, n, np.random.default_rng(seed))
    code = np.zeros((len(phis), len(Ss), n), int)
    for i, ph in enumerate(phis):
        for j, S in enumerate(Ss):
            code[i, j] = simulate(cfg, Y0, t0, 3, V_swim=ph * cfg.U0,
                                  S=S)["code"]
        if verbose:
            print("  Phi = %g done" % ph, flush=True)
    return dict(phis=np.asarray(phis), Ss=np.asarray(Ss), code=code)


def turbulence_information(cfg=None, levels=TURB_LEVELS, n_pts=300, K=24,
                           strategies=INFO_STRATEGIES, seed=SEED,
                           verbose=True):
    """How much the release position still tells about the outcome.

    ``n_pts`` release points on the wall face at phase 0, each run in
    ``K`` independent realizations of the turbulence (reef boundary
    layer on, sinusoidal pulsing). With ``H(O)`` the entropy of the
    outcome over all runs and ``H(O|x)`` the mean entropy over the
    realizations at one point, the position information is
    ``I = H(O) - H(O|x)`` and ``R = I / H(O)`` the share of the outcome
    uncertainty that the release position resolves. The plug-in
    entropies are corrected with the Miller-Madow term.
    """
    base = (cfg or Config()).with_(bl_delta=3.0)
    rng = np.random.default_rng(seed)
    x = np.repeat(rng.uniform(BASIN_X[0] + 1.0, 6.0, n_pts), K)
    z = np.repeat(rng.uniform(*BASIN_Z, n_pts), K)
    out = dict(levels=np.array(levels), strategies=np.array(strategies))

    def H(p, m):
        p = p[p > 0]
        return -(p * np.log2(p)).sum() + (p.size - 1) / (2 * m * np.log(2))

    for I_ in levels:
        c = base.with_(turb_I=I_)
        Y0 = initial_state(c, x, 0.0, z, 0.0)
        for s in strategies:
            code = simulate(c, Y0, 0.0, s)["code"].reshape(n_pts, K)
            nO = len(OUTCOMES)
            Hall = H(np.bincount(code.ravel(), minlength=nO) / code.size,
                     code.size)
            Hc = np.mean([H(np.bincount(r, minlength=nO) / K, K)
                          for r in code])
            Hc = min(Hc, Hall)
            pe = np.isin(code, GOOD).mean(1)
            out["H_%g_%d" % (I_, s)] = Hall
            out["Hc_%g_%d" % (I_, s)] = Hc
            out["R_%g_%d" % (I_, s)] = (Hall - Hc) / Hall if Hall > 0 \
                else np.nan
            out["pesc_%g_%d" % (I_, s)] = pe
        if verbose:
            print("  I = %g done" % I_, flush=True)
    out["x"], out["z"] = x[::K], z[::K]
    return out


def turbulence_exponents(cfg=None, I_=0.15, n=1500,
                         strategies=INFO_STRATEGIES):
    """Uncertainty exponents with and without turbulence.

    Pairs of releases share a realization (same index and ensemble
    size), so the exponent measures the roughness of the basins of one
    sea state. Smooth control rules, ``dt = 0.1 s``; reef boundary
    layer on in both cases.
    """
    base = (cfg or Config()).with_(bl_delta=3.0)
    out = {}
    for tag, c in (("calm", base), ("turb", base.with_(turb_I=I_))):
        r = robustness(0.1, 0.02, c, n=n, strategies=strategies)
        for k, (f, a) in r.items():
            out["%s_f_%d" % (tag, k)] = f
            out["%s_alpha_%d" % (tag, k)] = a
    out["I"] = I_
    out["deltas"] = np.array((0.003, 0.01, 0.03, 0.1, 0.3, 1.0))
    return out
