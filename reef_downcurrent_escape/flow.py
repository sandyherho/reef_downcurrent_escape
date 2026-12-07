"""The pulsed two-cell circulation at a reef wall.

In the vertical plane through the downcurrent, with ``X = x / D`` and
``Z = z / D`` (``z`` positive downward), the streamfunction is

    psi = (U0 D / pi) sin(pi f(X, t)) h(Z),
    f = a(t) X^2 + (1 - 2 a(t)) X,   a(t) = eps sin(omega t),

with ``h(Z) = sin(pi Z)`` in the cells (``0 <= Z <= 1``) and
``h(Z) = -pi s (1 + s / delta) exp(-s / delta)``, ``s = Z - 1``,
below them, a continuation that matches ``h`` and its first two
derivatives at the cell bottom and lets the circulation die out over a
few ``delta D``. The horizontal velocity below the cells keeps its sign
down to ``s = 1.62 delta`` and is never reversed by more than
``0.25 U0``. The
velocity is ``u = -d psi / dz``, ``w = d psi / dx``. The wall
``x = 0``, the surface ``z = 0`` and the cell bottom ``z = D`` are
streamlines, so water does not cross them; the wall cell
(``0 < x < D``) sinks along the wall face and the offshore cell
(``D < x < 2D``) rises along their common boundary. The pulsation moves
that boundary back and forth, which breaks the heteroclinic connection
between the cells into lobes. Along the wall the flow decays as
``sech^2(y / Ly)``, with no along-wall velocity, so the field stays
exactly divergence-free.

Realistic sea
-------------
Three optional layers, all off by default, make the water seen by the
divers more realistic while keeping it divergence-free. Each diver gets
its own realization of the random parts (:func:`make_sea`), drawn
reproducibly from ``cfg.sea_seed`` and the ensemble size.

* Reef boundary layer (``bl_delta > 0``). The streamfunction is
  multiplied by ``b(x) = Phi(x) / x`` with ``Phi' = phi``, the log-law
  profile ``phi = min(1, ln(1 + x / z0) / ln(1 + delta_bl / z0))``.
  Next to the wall the downflow ``w = d psi / dx`` then follows the log
  law exactly; beyond ``delta_bl`` the cells are only weakened by the
  displacement thickness, ``b = 1 - Delta / x``.
* Irregular pulsing (``pulse_bw > 0``). The sinusoid ``eps sin(omega
  t)`` is replaced by a narrow-band random signal with the same rms,
  ``eps sum_j c_j sin(omega_j t + phi_j)``, ``omega_j = omega (1 + bw
  xi_j)``, softly limited below 0.45 so that the cells stay ordered.
* Turbulence (``turb_I > 0``). A random sum of Fourier modes of the
  streamfunction with eddies from ``turb_Lmax`` down to ``turb_Lmin``,
  a Kolmogorov ``k^(-5/3)`` spectrum, rms velocity ``turb_I U0`` per
  component and eddy turnover frequencies; a wall factor ``(1 -
  exp(-x / l))^2`` brings it to rest at the reef.
"""

import numpy as np

A_MAX = 0.45      # soft limit of the irregular pulsation amplitude


def vertical_profile(Z, delta):
    """``h(Z)`` and its first two derivatives (see module docstring)."""
    Z = np.asarray(Z, float)
    pi = np.pi
    below = Z > 1
    y = np.where(below, Z - 1, 0.0) / delta
    E = np.exp(-y)
    h = np.where(below, -pi * delta * y * (1 + y) * E, np.sin(pi * Z))
    hp = np.where(below, -pi * E * (1 + y - y * y), pi * np.cos(pi * Z))
    hpp = np.where(below, pi / delta * E * y * (3 - y),
                   -pi * pi * np.sin(pi * Z))
    return h, hp, hpp


def _parts(cfg, x, z, t, a=None, a_t=None):
    """Shared terms of the velocity and its derivatives."""
    X, Z = x / cfg.D, z / cfg.D
    om = cfg.omega
    if a is None:
        a = cfg.eps * np.sin(om * t)
        a_t = cfg.eps * om * np.cos(om * t)
    f = a * X * X + (1 - 2 * a) * X
    fX = 2 * a * X + (1 - 2 * a)
    sf, cf = np.sin(np.pi * f), np.cos(np.pi * f)
    h, hp, hpp = vertical_profile(Z, cfg.delta)
    return X, a, a_t, f, fX, sf, cf, h, hp, hpp


def along_wall(cfg, y):
    """Along-wall profile ``sech^2(y / Ly)`` and its y-derivative."""
    s = 1.0 / np.cosh(y / cfg.Ly)
    g = s * s
    return g, -2 * g * np.tanh(y / cfg.Ly) / cfg.Ly


def velocity_2d(cfg, x, z, t):
    """Velocity ``(u, w)`` in the plane ``y = 0`` (m s^-1).

    Zero beyond the offshore cell, ``x > 2 D``.
    """
    X, a, a_t, f, fX, sf, cf, h, hp, hpp = _parts(cfg, x, z, t)
    inside = (X >= 0) & (X <= 2)
    u = np.where(inside, -cfg.U0 / np.pi * sf * hp, 0.0)
    w = np.where(inside, cfg.U0 * cf * h * fX, 0.0)
    return u, w


def gradients_2d(cfg, x, z, t, a=None, a_t=None, psi=False):
    """Velocity and its derivatives in the plane ``y = 0``.

    ``a, a_t`` override the sinusoidal pulsation; with ``psi`` the
    streamfunction and its time derivative are returned as well.

    Returns
    -------
    dict
        ``u, w`` and ``u_t, u_x, u_z, w_t, w_x, w_z`` (SI units).
    """
    X, a, a_t, f, fX, sf, cf, h, hp, hpp = _parts(cfg, x, z, t, a, a_t)
    U, D = cfg.U0, cfg.D
    pi = np.pi
    f_t = a_t * (X * X - 2 * X)
    fX_t = a_t * (2 * X - 2)
    fXX = 2 * a
    out = dict(
        u=-U / pi * sf * hp,
        w=U * cf * h * fX,
        u_x=-U * cf * fX * hp / D,
        u_z=-U / pi * sf * hpp / D,
        u_t=-U * cf * f_t * hp,
        w_x=U * (-pi * sf * fX * fX + cf * fXX) * h / D,
        w_z=U * cf * hp * fX / D,
        w_t=U * h * (-pi * sf * f_t * fX + cf * fX_t),
    )
    if psi:
        out["psi"] = U * D / pi * sf * h
        out["psi_t"] = U * D * cf * f_t * h
    inside = (X >= 0) & (X <= 2)
    for k in out:
        out[k] = np.where(inside, out[k], 0.0)
    return out


def streamfunction(cfg, x, z, t):
    """Streamfunction in the plane ``y = 0`` (m^2 s^-1)."""
    X, a, a_t, f, fX, sf, cf, h, hp, hpp = _parts(cfg, x, z, t)
    return np.where((X >= 0) & (X <= 2), cfg.U0 * cfg.D / np.pi * sf * h,
                    0.0)


def fluid_state(cfg, x, y, z, t, sea=None):
    """Fluid velocity and acceleration at the diver.

    ``sea`` holds the realizations of the realistic layers for these
    divers (see :func:`make_sea`); without it and with no boundary layer
    the idealized flow is used.

    Returns
    -------
    u, w : ndarray
        Horizontal (offshore) and vertical (downward) velocity.
    au, aw : ndarray
        Components of the material acceleration ``Du/Dt`` of the fluid.

    Notes
    -----
    With ``u = g(y) u2(x, z, t)``, ``v = 0`` and ``w = g(y) w2``,
    ``Du/Dt = g u2_t + g^2 (u2 u2_x + w2 u2_z)`` and likewise for ``w``.
    """
    if sea is None and cfg.bl_delta <= 0:
        d = gradients_2d(cfg, x, z, t)
    else:
        d = realistic_gradients(cfg, x, z, t, sea)
    g, _ = along_wall(cfg, y)
    u, w = g * d["u"], g * d["w"]
    au = g * d["u_t"] + g * g * (d["u"] * d["u_x"] + d["w"] * d["u_z"])
    aw = g * d["w_t"] + g * g * (d["u"] * d["w_x"] + d["w"] * d["w_z"])
    return u, w, au, aw


# ------------------------------------------------------------- realism
def wall_layer(cfg, x):
    """Boundary-layer factor ``b = Phi / x`` and its x-derivatives.

    ``Phi`` is the integral of the log-law profile ``phi`` (module
    docstring), so that ``d(b x)/dx = phi``.
    """
    d0, z0 = cfg.bl_delta, cfg.bl_z0
    x = np.maximum(np.asarray(x, float), 1e-3)
    lam = np.log1p(d0 / z0)
    inner = x < d0
    xi = np.minimum(x, d0)
    L = np.log1p(xi / z0)
    Phi_in = ((xi + z0) * L - xi) / lam
    Phi_d = ((d0 + z0) * lam - d0) / lam
    Phi = np.where(inner, Phi_in, Phi_d + (x - d0))
    phi = np.where(inner, L / lam, 1.0)
    dphi = np.where(inner, 1.0 / ((xi + z0) * lam), 0.0)
    b = Phi / x
    b1 = phi / x - Phi / x ** 2
    b2 = dphi / x - 2 * phi / x ** 2 + 2 * Phi / x ** 3
    return b, b1, b2


def displacement_thickness(cfg):
    """``Delta = delta_bl - Phi(delta_bl)`` (m) of the reef boundary layer."""
    if cfg.bl_delta <= 0:
        return 0.0
    lam = np.log1p(cfg.bl_delta / cfg.bl_z0)
    return cfg.bl_delta - ((cfg.bl_delta + cfg.bl_z0) * lam
                           - cfg.bl_delta) / lam


def make_sea(cfg, n):
    """Random parts of the realistic sea for ``n`` divers, or ``None``.

    Reproducible from ``cfg.sea_seed`` and ``n``: two ensembles of the
    same size see the same realizations, diver by diver, so that pairs
    of nearby releases share their water.
    """
    if cfg.pulse_bw <= 0 and cfg.turb_I <= 0:
        return None
    rng = np.random.default_rng([cfg.sea_seed, n])
    sea = {}
    if cfg.pulse_bw > 0:
        J = cfg.pulse_modes
        sea["p_om"] = cfg.omega * (1 + cfg.pulse_bw
                                   * rng.standard_normal((n, J)))
        sea["p_ph"] = rng.uniform(0, 2 * np.pi, (n, J))
    if cfg.turb_I > 0:
        M = cfg.turb_modes
        k_lo, k_hi = 2 * np.pi / cfg.turb_Lmax, 2 * np.pi / cfg.turb_Lmin
        j = (np.arange(M) + rng.uniform(0, 1, (n, M))) / M
        k = k_lo * (k_hi / k_lo) ** j
        wgt = k ** (-2.0 / 3.0)
        wgt /= wgt.sum(axis=1, keepdims=True)
        ang = rng.uniform(0, 2 * np.pi, (n, M))
        ut = cfg.turb_I * cfg.U0
        sea["kx"], sea["kz"] = k * np.cos(ang), k * np.sin(ang)
        sea["A"] = 2 * ut * np.sqrt(wgt) / k
        sea["om"] = (k * ut * (k / k_lo) ** (-1.0 / 3.0)
                     * rng.standard_normal((n, M)))
        sea["ph"] = rng.uniform(0, 2 * np.pi, (n, M))
    return sea


def sea_take(sea, idx):
    """Realizations of a subset of divers."""
    return None if sea is None else {k: v[idx] for k, v in sea.items()}


def pulsation(cfg, t, sea):
    """Pulsation ``a(t)`` and ``a_t`` for each diver."""
    if sea is None or "p_om" not in sea:
        return (cfg.eps * np.sin(cfg.omega * t),
                cfg.eps * cfg.omega * np.cos(cfg.omega * t))
    J = sea["p_om"].shape[1]
    th = sea["p_om"] * np.asarray(t, float)[..., None] + sea["p_ph"]
    c = cfg.eps / np.sqrt(J)
    a0 = c * np.sin(th).sum(-1)
    a0_t = c * (sea["p_om"] * np.cos(th)).sum(-1)
    r8 = (a0 / A_MAX) ** 8
    a = a0 / (1 + r8) ** 0.125
    return a, a0_t * (1 + r8) ** (-1.125)


def realistic_gradients(cfg, x, z, t, sea):
    """Velocity and derivatives of the realistic sea in ``y = 0``.

    Same keys as :func:`gradients_2d`.
    """
    a, a_t = pulsation(cfg, t, sea)
    d = gradients_2d(cfg, x, z, t, a, a_t, psi=cfg.bl_delta > 0)
    if cfg.bl_delta > 0:
        b, b1, b2 = wall_layer(cfg, x)
        P, Pt = d.pop("psi"), d.pop("psi_t")
        u, w = d["u"], d["w"]
        d = dict(u=b * u, w=b * w + b1 * P,
                 u_x=b1 * u + b * d["u_x"], u_z=b * d["u_z"],
                 u_t=b * d["u_t"],
                 w_x=b2 * P + 2 * b1 * w + b * d["w_x"],
                 w_z=-b1 * u + b * d["w_z"],
                 w_t=b * d["w_t"] + b1 * Pt)
    if sea is not None and "kx" in sea:
        kx, kz, A = sea["kx"], sea["kz"], sea["A"]
        om = sea["om"]
        xx = np.asarray(x, float)[..., None]
        th = (kx * xx + kz * np.asarray(z, float)[..., None]
              + om * np.asarray(t, float)[..., None] + sea["ph"])
        S, Cc = np.sin(th), np.cos(th)
        psi = (A * S).sum(-1)
        px = (A * kx * Cc).sum(-1)
        pz = (A * kz * Cc).sum(-1)
        pt = (A * om * Cc).sum(-1)
        pxx = -(A * kx * kx * S).sum(-1)
        pzz = -(A * kz * kz * S).sum(-1)
        pxz = -(A * kx * kz * S).sum(-1)
        pxt = -(A * kx * om * S).sum(-1)
        pzt = -(A * kz * om * S).sum(-1)
        ell = cfg.turb_wall
        E = np.exp(-np.maximum(x, 0.0) / ell)
        m = (1 - E) ** 2
        m1 = 2 * (1 - E) * E / ell
        m2 = 2 * E * (2 * E - 1) / ell ** 2
        inside = (x >= 0) & (x <= 2 * cfg.D)
        m, m1, m2 = (np.where(inside, q, 0.0) for q in (m, m1, m2))
        d["u"] = d["u"] - m * pz
        d["w"] = d["w"] + m * px + m1 * psi
        d["u_x"] = d["u_x"] - m1 * pz - m * pxz
        d["u_z"] = d["u_z"] - m * pzz
        d["u_t"] = d["u_t"] - m * pzt
        d["w_x"] = d["w_x"] + m2 * psi + 2 * m1 * px + m * pxx
        d["w_z"] = d["w_z"] + m1 * pz + m * pxz
        d["w_t"] = d["w_t"] + m * pxt + m1 * pt
    return d


def rk4_tracers(cfg, x, z, t0, t1, dt):
    """Advect fluid tracers in the plane ``y = 0`` with classical RK4."""
    n = max(1, int(np.ceil(abs(t1 - t0) / dt)))
    h = (t1 - t0) / n
    x, z, t = np.array(x, float), np.array(z, float), float(t0)
    for _ in range(n):
        k1 = velocity_2d(cfg, x, z, t)
        k2 = velocity_2d(cfg, x + 0.5 * h * k1[0], z + 0.5 * h * k1[1],
                         t + 0.5 * h)
        k3 = velocity_2d(cfg, x + 0.5 * h * k2[0], z + 0.5 * h * k2[1],
                         t + 0.5 * h)
        k4 = velocity_2d(cfg, x + h * k3[0], z + h * k3[1], t + h)
        x = x + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        z = z + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        t += h
    return x, z


def ftle(cfg, nx, nz, t0, T, dt=0.5, pad=1e-3):
    """Finite-time Lyapunov exponent of the fluid in the plane y = 0.

    Parameters
    ----------
    nx, nz : int
        Grid points in ``x`` (over the two cells) and ``z``.
    t0 : float
        Start time (s).
    T : float
        Integration time (s); negative for the backward FTLE.
    dt : float
        Step of the tracer integration (s).
    pad : float
        Fraction of ``D`` kept clear of the boundaries.

    Returns
    -------
    x, z, sigma : ndarray
        Grid (m) and FTLE (s^-1), shape (nz, nx).
    """
    D = cfg.D
    x = np.linspace(pad * D, (2 - pad) * D, nx)
    z = np.linspace(pad * D, (1 - pad) * D, nz)
    Xg, Zg = np.meshgrid(x, z)
    xf, zf = rk4_tracers(cfg, Xg.ravel(), Zg.ravel(), t0, t0 + T, dt)
    xf, zf = xf.reshape(Xg.shape), zf.reshape(Xg.shape)
    dxx = np.gradient(xf, x, axis=1)
    dxz = np.gradient(xf, z, axis=0)
    dzx = np.gradient(zf, x, axis=1)
    dzz = np.gradient(zf, z, axis=0)
    c11 = dxx ** 2 + dzx ** 2
    c12 = dxx * dxz + dzx * dzz
    c22 = dxz ** 2 + dzz ** 2
    tr, det = c11 + c22, c11 * c22 - c12 ** 2
    lam = 0.5 * tr + np.sqrt(np.maximum(0.25 * tr ** 2 - det, 0.0))
    return x, z, np.log(np.sqrt(np.maximum(lam, 1.0))) / abs(T)
