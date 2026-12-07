"""Linear stability of delayed buoyancy control at the neutral depth.

Derivation
----------
Let ``zeta = z - z_n`` be the departure from the neutral depth and
``sigma`` the gas added to the compensator (surface liters). Expanding
the net sinking force of :func:`theory.net_sinking_force` to first order
about ``zeta = 0``, ``sigma = 0`` gives

    m_eff zeta'' = kappa zeta - c zeta' - beta sigma,

with the Boyle stiffness ``kappa = dB/dz`` (:func:`theory.boyle_stiffness`)
and ``beta = rho g / (1 + z_n / H)`` (N per surface liter). Quadratic
drag has no first-order part at rest, so ``c = 0`` for a hovering
diver; ``c > 0`` stands for linear damping such as sculling.

The compensator is driven by the delayed vertical motion. In rate form

    sigma'(t) = K_p zeta'(t - tau) + K_d zeta''(t - tau),

so that ``sigma(t) = K_p zeta(t - tau) + K_d zeta'(t - tau)``: a delayed
proportional-derivative (PD) law on depth. Responding to vertical speed
alone (``K_d = 0``), as the threshold rule of strategy S2 does, is
therefore delayed *proportional* control of depth. With the Boyle rate
``omega_B = (kappa / m_eff)^(1/2)``, the scaled time ``omega_B t``, the
scaled delay ``theta = omega_B tau`` and the scaled gains

    P = beta K_p / kappa,   D = beta K_d omega_B / kappa,
    g = c / (2 m_eff omega_B),

the linearized motion is the delayed PD-controlled inverted pendulum

    zeta'' + 2 g zeta' - zeta + P zeta(t - theta) + D zeta'(t - theta) = 0,

with characteristic function

    chi(s) = s^2 + 2 g s - 1 + (P + D s) exp(-s theta).

Stability boundaries (D-subdivision)
------------------------------------
A real root crosses at ``s = 0`` on the line ``P = 1``. A pair of roots
crosses at ``s = +- i W`` on the curve

    P(W) = (1 + W^2) cos(W theta) + 2 g W sin(W theta),
    D(W) = [(1 + W^2) sin(W theta) - 2 g W cos(W theta)] / W.

For ``g = 0`` the stable region is bounded by ``P = 1`` and the arc
``0 < W theta < W* theta`` of this curve, and it vanishes at the
critical scaled delay ``theta_c = 2^(1/2)``, i.e. ``tau_c = 2^(1/2) /
omega_B``. For ``g = 0`` and ``D = 0`` no delay ``theta > 0`` and no
gain ``P`` give stability.

Numerical methods
-----------------
* Rightmost characteristic roots by Chebyshev collocation of the
  infinitesimal generator of the solution semigroup (Breda, Maset and
  Vermiglio), refined by Newton iteration on ``chi``.
* An independent check by first-order semi-discretization (Insperger
  and Stepan): the delayed term is interpolated linearly over each step
  of length ``tau / r``, the step map is formed exactly with matrix
  exponentials, and its spectral radius ``mu`` gives the growth rate
  ``ln(mu) / h``.
* A second independent check by direct integration of the delay
  equation with the classical Runge-Kutta method.
"""

import numpy as np
from scipy.linalg import eig, expm

from . import theory as th
from .params import G, H_ATM, LITER, RHO


# ------------------------------------------------------------ scalings
def vertical_scales(cfg, z_n=None, S=None):
    """Dimensional constants of the linearized vertical motion.

    Returns
    -------
    dict
        ``kappa`` (N m^-1), ``beta`` (N per surface liter), ``m_eff``
        (kg), ``omega_B`` (s^-1), ``T_B = 1 / omega_B`` (s) and
        ``tau_c = 2^(1/2) T_B`` (s), the largest delay at which a
        delayed PD law can hold an undamped diver at the neutral depth.
    """
    z_n = cfg.z_neutral if z_n is None else z_n
    S = cfg.S if S is None else S
    kappa = float(th.boyle_stiffness(z_n, S))
    beta = RHO * G * LITER / (1 + z_n / H_ATM)
    m = cfg.m_eff
    om = np.sqrt(kappa / m)
    return dict(kappa=kappa, beta=beta, m_eff=m, omega_B=om, T_B=1 / om,
                tau_c=np.sqrt(2) / om)


def gains_to_scaled(cfg, K_p, K_d):
    """Scaled gains (P, D) from dimensional gains.

    ``K_p`` in surface liters per meter, ``K_d`` in surface liters per
    (m s^-1).
    """
    v = vertical_scales(cfg)
    return (v["beta"] * K_p / v["kappa"],
            v["beta"] * K_d * v["omega_B"] / v["kappa"])


def scaled_to_gains(cfg, P, D):
    """Dimensional gains (K_p, K_d) from scaled gains."""
    v = vertical_scales(cfg)
    return (P * v["kappa"] / v["beta"],
            D * v["kappa"] / (v["beta"] * v["omega_B"]))


# ------------------------------------------------- characteristic roots
def char(s, P, D, theta, g=0.0):
    """Characteristic function chi(s) and its derivative."""
    e = np.exp(-s * theta)
    f = s * s + 2 * g * s - 1 + (P + D * s) * e
    df = 2 * s + 2 * g + D * e - theta * (P + D * s) * e
    return f, df


def boundary(theta, g=0.0, n=2000, wmax=None):
    """Hopf (s = i W) boundary curve of the D-subdivision.

    Returns ``W``, ``P(W)`` and ``D(W)``; the static boundary is the
    line ``P = 1``.
    """
    wmax = wmax or 2 * np.pi / theta
    W = np.linspace(1e-6, wmax, n)
    c, s = np.cos(W * theta), np.sin(W * theta)
    P = (1 + W * W) * c + 2 * g * W * s
    D = ((1 + W * W) * s - 2 * g * W * c) / W
    return W, P, D


def _clip(poly, k, c, keep_below):
    """One Sutherland-Hodgman pass against the line x_k = c."""
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        ina = a[k] <= c if keep_below else a[k] >= c
        inb = b[k] <= c if keep_below else b[k] >= c
        if ina:
            out.append(a)
        if ina != inb:
            f = (c - a[k]) / (b[k] - a[k])
            out.append(a + f * (b - a))
    return out


def stable_area(theta, box=(0.0, 4.0, 0.0, 4.0), n=20000):
    """Area of the stable region (g = 0) inside a box of (P, D).

    The region is bounded by ``P = 1`` and the first arc of the Hopf
    curve; the polygon is clipped to the box exactly.
    """
    if theta >= np.sqrt(2.0):
        return 0.0
    W, P, D = boundary(theta, 0.0, n=n, wmax=np.pi / theta)
    k = np.argmax((P < 1) & (W > 1e-3))
    poly = [np.array(v) for v in zip(np.r_[P[:k + 1], 1.0],
                                     np.r_[D[:k + 1], D[0]])]
    p0, p1, d0, d1 = box
    for kk, c, below in ((0, p0, False), (0, p1, True), (1, d0, False),
                         (1, d1, True)):
        poly = _clip(poly, kk, c, below)
        if not poly:
            return 0.0
    x = np.array([q[0] for q in poly])
    y = np.array([q[1] for q in poly])
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def critical_delay(g=0.0, lo=0.05, hi=20.0):
    """Largest scaled delay at which some gains (P, D) are stable.

    Closed form ``2^(1/2)`` for ``g = 0``; otherwise found by bisection
    on the sign of the best achievable spectral abscissa.
    """
    if g == 0:
        return np.sqrt(2.0)
    from scipy.optimize import brentq
    return brentq(lambda th_: best_gains(th_, g, P0=(0.9, 4.0),
                                         D0=(0.0, 4.0))[2], lo, hi,
                  xtol=1e-4)


def _cheb(N):
    """Chebyshev nodes on [-1, 1] (x_0 = 1) and differentiation matrix."""
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.r_[2.0, np.ones(N - 1), 2.0] * (-1.0) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    Dm = np.outer(c, 1 / c) / (dX + np.eye(N + 1))
    Dm -= np.diag(Dm.sum(axis=1))
    return x, Dm


def rightmost(P, D, theta, g=0.0, N=24, k=4, refine=True):
    """Rightmost characteristic roots by spectral collocation.

    The delay equation is written as ``y' = A0 y + A1 y(t - theta)``
    with ``y = (zeta, zeta')`` and the infinitesimal generator is
    collocated at ``N + 1`` Chebyshev points of ``[-theta, 0]``.

    Returns the ``k`` roots of largest real part, sorted.
    """
    A0 = np.array([[0.0, 1.0], [1.0, -2 * g]])
    A1 = np.array([[0.0, 0.0], [-P, -D]])
    x, Dm = _cheb(N)
    Dm = Dm * (2.0 / theta)               # map [-1, 1] -> [-theta, 0]
    m = 2 * (N + 1)
    L = np.zeros((m, m))
    L[2:, :] = np.kron(Dm[1:, :], np.eye(2))
    L[:2, :2] = A0
    L[:2, -2:] += A1
    lam = eig(L, right=False)
    lam = lam[np.isfinite(lam)]
    lam = lam[np.argsort(-lam.real)][:k]
    if refine:
        out = []
        for s in lam:
            for _ in range(30):
                f, df = char(s, P, D, theta, g)
                step = f / df
                s = s - step
                if abs(step) < 1e-13:
                    break
            out.append(s)
        lam = np.array(out)
        lam = lam[np.argsort(-lam.real)]
    return lam


def spectral_abscissa(P, D, theta, g=0.0, N=24):
    """Real part of the rightmost root."""
    return float(rightmost(P, D, theta, g, N=N, k=2)[0].real)


def n_unstable(P, D, theta, g=0.0, N=24):
    """Number of roots with positive real part."""
    lam = rightmost(P, D, theta, g, N=N, k=12, refine=False)
    return int((lam.real > 1e-9).sum())


def stability_chart(theta, Ps, Ds, g=0.0, N=20):
    """Spectral abscissa on a grid of scaled gains (shape (nD, nP))."""
    out = np.empty((len(Ds), len(Ps)))
    for i, D in enumerate(Ds):
        for j, P in enumerate(Ps):
            out[i, j] = rightmost(P, D, theta, g, N=N, k=1,
                                  refine=False)[0].real
    return out


def best_gains(theta, g=0.0, P0=(1.2, 3.0), D0=(0.0, 3.0), n=61):
    """Gains with the fastest decay (smallest spectral abscissa).

    A coarse grid search followed by Nelder-Mead.
    """
    from scipy.optimize import minimize
    Ps = np.linspace(*P0, n)
    Ds = np.linspace(*D0, n)
    ch = stability_chart(theta, Ps, Ds, g, N=16)
    i, j = np.unravel_index(np.argmin(ch), ch.shape)
    r = minimize(lambda q: spectral_abscissa(q[0], q[1], theta, g),
                 [Ps[j], Ds[i]], method="Nelder-Mead",
                 options=dict(xatol=1e-6, fatol=1e-9, maxiter=2000))
    return r.x[0], r.x[1], r.fun


# --------------------------------------------- independent cross-checks
def semi_discretization_rate(P, D, theta, g=0.0, r=80):
    """Growth rate by first-order semi-discretization.

    Returns ``ln(mu) / h`` with ``mu`` the spectral radius of the step
    map and ``h = theta / r``.
    """
    A = np.array([[0.0, 1.0], [1.0, -2 * g]])
    B = np.array([[0.0, 0.0], [-P, -D]])
    h = theta / r
    # Van Loan: integrals of exp(A (h - s)) (1, s/h) ds by one exponential
    M = np.zeros((6, 6))
    M[:2, :2] = A
    M[:2, 2:4] = np.eye(2)
    M[2:4, 4:6] = np.eye(2) / h
    E = expm(M * h)
    Phi = E[:2, :2]
    I0 = E[:2, 2:4]                       # int exp(A(h-s)) ds
    I1 = I0 - E[:2, 4:6]                  # int exp(A(h-s)) s/h ds
    R_old = (I0 - I1) @ B                 # weight of x(t_i - tau)
    R_new = I1 @ B                        # weight of x(t_i - tau + h)
    n = 2 * (r + 1)
    F = np.zeros((n, n))
    F[:2, :2] = Phi
    F[:2, -2:] += R_old
    F[:2, -4:-2] += R_new
    F[2:, :-2] = np.eye(n - 2)
    mu = np.abs(np.linalg.eigvals(F)).max()
    return np.log(mu) / h


def integrate_linear(P, D, theta, g=0.0, t_end=60.0, h=None, y0=1e-6):
    """Direct RK4 integration of the scaled linear delay equation.

    The history is constant (``zeta = y0``, ``zeta' = 0``) and delayed
    values at half steps are interpolated linearly.
    Returns times and ``zeta``.
    """
    r = 200 if h is None else int(round(theta / h))
    h = theta / r
    n = int(round(t_end / h))
    Y = np.zeros((n + r + 1, 2))
    Y[: r + 1, 0] = y0

    def f(y, yd):
        return np.array([y[1], y[0] - 2 * g * y[1] - P * yd[0]
                         - D * yd[1]])

    for i in range(r, n + r):
        d0, d1 = Y[i - r], Y[i - r + 1]
        dm = 0.5 * (d0 + d1)
        y = Y[i]
        k1 = f(y, d0)
        k2 = f(y + 0.5 * h * k1, dm)
        k3 = f(y + 0.5 * h * k2, dm)
        k4 = f(y + h * k3, d1)
        Y[i + 1] = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    t = (np.arange(n + r + 1) - r) * h
    return t[r:], Y[r:, 0]


def growth_rate_from_series(t, x, t_lo):
    """Exponential growth rate of the envelope of ``x`` for ``t > t_lo``.

    The envelope is the running maximum of ``|x|`` over windows of
    ``(t_end - t_lo) / 12``; its logarithm is fitted with a straight
    line.
    """
    sel = t >= t_lo
    t, a = t[sel], np.abs(x[sel])
    if t.size < 24:
        return np.nan
    nw = 12
    edges = np.linspace(t[0], t[-1], nw + 1)
    tm, am = [], []
    for a0, a1 in zip(edges[:-1], edges[1:]):
        w = (t >= a0) & (t < a1)
        if w.any() and a[w].max() > 0:
            k = np.argmax(a[w])
            tm.append(t[w][k])
            am.append(a[w][k])
    if len(tm) < 3:
        return np.nan
    return np.polyfit(tm, np.log(am), 1)[0]
