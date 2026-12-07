"""Divers in the downcurrent: dynamics, strategies, outcomes.

Each diver is a rigid body of mass ``m`` and displaced volume ``V``
(neutral at the trim depth), with added mass ``Cm rho V``. Its velocity
``v`` obeys

    (m + Cm rho V) dv/dt = (1 + Cm) rho V Du/Dt
                           + 0.5 rho CdA |u - v| (u - v)
                           + B(z, dS) e_z + T e_s ,

where ``u`` is the water velocity at the diver, ``Du/Dt`` its material
acceleration, ``B`` the net sinking force of Boyle's law (see
:mod:`theory`), ``e_z`` the downward unit vector and ``T e_s`` the fin
thrust. The compensator gas ``dS`` (surface liters) and the cylinder
gas follow

    d(dS)/dt = q_inflate (inflating) or -q_vent (1 + z/H) (venting),
    d(gas)/dt = -sac (1 + z/H) (1 + k_work chi) - q_inflate (inflating),

with ``chi = 1`` while finning. With the ``"pd"`` compensator law the
inflation rate is ``K_p w(t - tau) + K_d w'(t - tau)``, cut at the
inflator and dump-valve rates (see :mod:`stability`). A diver finning
upward stops kicking while rising faster than ``w_vent``, judged with
the same delay. Fin thrust and compensator commands
are held fixed over each step (zero-order hold) and the compensator
command uses the vertical velocity of ``t_delay`` seconds earlier. The
over-pressure valve caps the compensator volume and the wall is
impermeable.
"""

import numpy as np

from .flow import fluid_state, make_sea, sea_take
from .params import (DEEP, GAS, H_ATM, LITER, OFF, RAPID, RHO, SIDE,
                     SWIM_DIR, UNRESOLVED, UP, USES_BCD, G)

X_WALL = 0.3       # closest approach of the diver's center to the wall (m)
NVAR = 8           # x, y, z, vx, vy, vz, dS, gas


def _rhs(cfg, Y, t, swim, thrust, S, inflate, vent, sea=None):
    """Time derivative of the state ``Y`` (shape (8, n))."""
    x, y, z, vx, vy, vz, dS, gas = Y
    u, w, au, aw = fluid_state(cfg, x, y, z, t, sea)
    rx, ry, rz = u - vx, -vy, w - vz
    rr = np.sqrt(rx * rx + ry * ry + rz * rz)
    cd = 0.5 * RHO * cfg.CdA * rr
    zz = np.maximum(z, -0.5 * H_ATM)
    amb = 1 + zz / H_ATM
    S_bcd0 = cfg.S_bcd0 * S / cfg.S
    buoy = RHO * G * LITER * (S / (1 + cfg.z_neutral / H_ATM)
                              - (S + dS) / amb)
    am = (1 + cfg.Cm) * RHO * cfg.volume
    me = cfg.m_eff
    ax = (am * au + cd * rx + thrust * swim[0]) / me
    ay = (cd * ry + thrust * swim[1]) / me
    az = (am * aw + cd * rz + buoy + thrust * swim[2]) / me
    ddS = inflate * cfg.q_inflate - vent * cfg.q_vent * amb
    ddS = np.where((dS <= -S_bcd0) & (ddS < 0), 0.0, ddS)
    work = (thrust > 0).astype(float)
    dgas = -(cfg.sac * amb * (1 + cfg.k_work * work)
             + inflate * cfg.q_inflate)
    return np.array([vx, vy, vz, ax, ay, az, ddS, dgas])


def _sig(q):
    """Logistic switch used by the smooth controllers."""
    return 0.5 * (1 + np.tanh(0.5 * q))


def strict_escape(cfg, code, z_exit, gas, rise_strict):
    """Escapes that also meet the strict criterion.

    An escape is strict if the diver leaves no deeper than ``z_strict``,
    has never risen faster than ``w_strict`` over more than
    ``dz_strict`` without a pause, and keeps at least ``gas_strict``.
    """
    return (np.isin(code, (UP, SIDE, OFF)) & (z_exit <= cfg.z_strict)
            & (gas >= cfg.gas_strict) & (rise_strict <= cfg.dz_strict))


def release(cfg, n, rng, phase=None):
    """Random release on the wall face, at rest relative to the water.

    Returns the state (8, n) and the release times (pulsation phases).
    """
    x = rng.uniform(*_rel("REL_X"), n)
    y = rng.uniform(*_rel("REL_Y"), n)
    z = rng.uniform(*_rel("REL_Z"), n)
    if phase is None:
        t0 = rng.uniform(0, cfg.period, n)
    else:
        t0 = np.full(n, phase * cfg.period)
    return initial_state(cfg, x, y, z, t0), t0


def _rel(name):
    from . import params
    return getattr(params, name)


def initial_state(cfg, x, y, z, t0):
    """State with the diver moving with the water, no gas added.

    In a realistic sea each diver sees the realization of
    :func:`flow.make_sea` with the same index and ensemble size.
    """
    x, y, z, t0 = np.broadcast_arrays(*(np.asarray(a, float)
                                        for a in (x, y, z, t0)))
    n = x.size
    sea = make_sea(cfg, n)
    u, w, _, _ = fluid_state(cfg, x.ravel(), y.ravel(), z.ravel(),
                             t0.ravel(), sea)
    return np.array([x.ravel(), y.ravel(), z.ravel(), u.ravel(),
                     np.zeros(n), w.ravel(), np.zeros(n),
                     np.full(n, cfg.gas0)])


def simulate(cfg, Y0, t0, strategy, V_swim=None, S=None, record=None,
             t_max=None):
    """Integrate an ensemble of divers until each one exits.

    Parameters
    ----------
    cfg : Config
    Y0 : ndarray
        Initial states, shape (8, n).
    t0 : ndarray
        Start times (s) of each diver (sets the pulsation phase).
    strategy : int or ndarray
        Strategy code per diver (see ``params.STRATEGIES``).
    V_swim, S : ndarray, optional
        Per-diver fin speed (m s^-1) and compressible gas (surface
        liters); default from ``cfg``.
    record : int, optional
        Store the state of every diver every ``record`` steps.
    t_max : float, optional
        Run length (s); default ``cfg.t_max``.

    Returns
    -------
    dict
        ``code`` (outcome), ``t_exit`` (s since release), ``z_max``,
        ``gas`` (left at exit), ``dS`` (compensator gas at exit),
        ``final`` (state at exit) and, if ``record``, ``track`` with
        shape (frames, 8, n) (NaN after exit) and ``t_track``.
    """
    Y = np.array(Y0, float)
    n = Y.shape[1]
    t0 = np.broadcast_to(np.asarray(t0, float), (n,)).copy()
    strat = np.broadcast_to(np.asarray(strategy, int), (n,)).copy()
    Vs = np.broadcast_to(np.asarray(cfg.V_swim if V_swim is None
                                    else V_swim, float), (n,)).copy()
    Sg = np.broadcast_to(np.asarray(cfg.S if S is None else S, float),
                         (n,)).copy()
    t_max = cfg.t_max if t_max is None else t_max
    dt = cfg.dt
    nsteps = int(round(t_max / dt))
    nd = max(1, int(round(cfg.t_delay / dt))) + 1
    nb = nd + 1                  # buffer holds w(t - tau) and one older
    pd = cfg.bcd_law == "pd"
    sea = make_sea(cfg, n)

    # Swim directions and compensator use, fixed per diver.
    sdir = np.zeros((3, n))
    bcd = np.zeros(n, bool)
    for k, d in SWIM_DIR.items():
        sel = strat == k
        bcd[sel] = USES_BCD[k]
        if d is None:
            continue
        if d == "along":
            sgn = np.where(Y[1, sel] < 0, -1.0, 1.0)
            sdir[1, sel] = sgn
        else:
            sdir[:, sel] = np.array(d)[:, None]
    thrust_full = 0.5 * RHO * cfg.CdA * Vs ** 2 * (np.abs(sdir).sum(0) > 0)
    up_only = sdir[2] < 0

    code = np.full(n, UNRESOLVED)
    t_exit = np.full(n, t_max)
    zmax = Y[2].copy()
    final = Y.copy()
    acc = np.zeros(n)
    acc_s = np.zeros(n)          # ascent run faster than w_strict (m)
    rise_s = np.zeros(n)         # longest such run (m)
    hist = np.repeat(Y[5][None, :], nb, axis=0)   # delayed vz buffer
    act = np.arange(n)

    if record:
        nfr = nsteps // record + 1
        track = np.full((nfr, NVAR, n), np.nan)
        track[0] = Y
    for k in range(nsteps):
        if act.size == 0:
            break
        Ya = Y[:, act]
        ta = t0[act] + k * dt
        on = (k * dt) >= cfg.t_react
        vz_old = hist[(k + 1) % nb, act]
        b = bcd[act] & on
        if pd:
            az_old = (vz_old - hist[k % nb, act]) / dt
            rate = cfg.K_p * vz_old + cfg.K_d * az_old
            amb0 = 1 + Ya[2] / H_ATM
            inflate = b * np.clip(rate / cfg.q_inflate, 0.0, 1.0)
            vent = b * np.clip(-rate / (cfg.q_vent * amb0), 0.0, 1.0)
        elif cfg.w_smooth > 0:
            inflate = b * _sig((vz_old - cfg.w_inflate) / cfg.w_smooth)
            vent = b * _sig((-vz_old - cfg.w_vent) / cfg.w_smooth)
        else:
            inflate = (b & (vz_old > cfg.w_inflate)).astype(float)
            vent = (b & (vz_old < -cfg.w_vent)).astype(float)
        th = thrust_full[act] * on
        # Finning upward stops while the diver rises faster than w_vent.
        if cfg.w_smooth > 0:
            th = np.where(up_only[act],
                          th * (1 - _sig((-vz_old - cfg.w_vent)
                                         / cfg.w_smooth)), th)
        else:
            th = np.where(up_only[act] & (vz_old < -cfg.w_vent), 0.0, th)
        sw = sdir[:, act]
        Sa = Sg[act]
        sa = sea_take(sea, act)
        h = dt
        k1 = _rhs(cfg, Ya, ta, sw, th, Sa, inflate, vent, sa)
        k2 = _rhs(cfg, Ya + 0.5 * h * k1, ta + 0.5 * h, sw, th, Sa,
                  inflate, vent, sa)
        k3 = _rhs(cfg, Ya + 0.5 * h * k2, ta + 0.5 * h, sw, th, Sa,
                  inflate, vent, sa)
        k4 = _rhs(cfg, Ya + h * k3, ta + h, sw, th, Sa, inflate, vent, sa)
        Ya = Ya + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

        # Wall contact and compensator limits.
        hit = Ya[0] < X_WALL
        Ya[0] = np.where(hit, X_WALL, Ya[0])
        Ya[3] = np.where(hit, np.maximum(Ya[3], 0.0), Ya[3])
        amb = 1 + Ya[2] / H_ATM
        S0 = cfg.S_bcd0 * Sa / cfg.S
        Ya[6] = np.minimum(Ya[6], cfg.V_bcd_max * amb - S0)
        Ya[6] = np.maximum(Ya[6], -S0)
        Y[:, act] = Ya
        hist[k % nb, act] = Ya[5]
        zmax[act] = np.maximum(zmax[act], Ya[2])

        # Outcomes, in order of priority.
        rise = -Ya[5]
        acc[act] = np.where(rise > cfg.w_rapid, acc[act] + rise * h, 0.0)
        acc_s[act] = np.where(rise > cfg.w_strict, acc_s[act] + rise * h,
                              0.0)
        rise_s[act] = np.maximum(rise_s[act], acc_s[act])
        c = np.full(act.size, UNRESOLVED)
        c = np.where(np.abs(Ya[1]) > cfg.y_out, SIDE, c)
        c = np.where(Ya[0] > 2 * cfg.D, OFF, c)
        c = np.where(Ya[2] < cfg.z_safe, UP, c)
        c = np.where(acc[act] > cfg.dz_rapid, RAPID, c)
        c = np.where(Ya[2] > cfg.z_max, DEEP, c)
        c = np.where(Ya[7] <= 0, GAS, c)
        done = c != UNRESOLVED
        if done.any():
            idx = act[done]
            code[idx] = c[done]
            t_exit[idx] = (k + 1) * dt
            final[:, idx] = Ya[:, done]
            act = act[~done]
        if record and (k + 1) % record == 0:
            track[(k + 1) // record, :, act] = Y[:, act].T
    final[:, act] = Y[:, act]
    out = dict(code=code, t_exit=t_exit, z_max=zmax, gas=final[7],
               z_exit=final[2], rise_strict=rise_s,
               strict=strict_escape(cfg, code, final[2], final[7], rise_s),
               dS=final[6], final=final)
    if record:
        out["track"] = track
        out["t_track"] = np.arange(track.shape[0]) * record * dt
    return out
