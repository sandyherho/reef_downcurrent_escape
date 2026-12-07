"""Diagnostics of exits: basin entropy, uncertainty exponent, survival.

Basin entropy (Daza et al., Sci. Rep. 2016) divides a map of outcomes
into boxes of ``n x n`` cells. In each box the outcomes have the
empirical probabilities ``p_j`` and the Gibbs entropy
``S_i = -sum_j p_j ln p_j``. The basin entropy ``S_b`` is the mean of
``S_i`` over all boxes, the boundary basin entropy ``S_bb`` the mean
over the boxes that hold more than one outcome.

The uncertainty exponent (Grebogi et al., Phys. Lett. A 1983) measures
how the fraction ``f(delta)`` of initial conditions whose outcome
changes under a perturbation ``delta`` shrinks with ``delta``:
``f ~ delta^alpha``. A smooth boundary has ``alpha = 1``; a fractal one
``alpha < 1``, with boundary dimension ``d = 2 - alpha`` in a plane.
"""

import numpy as np


def basin_entropy(codes, n=5):
    """Basin entropy ``S_b`` and boundary basin entropy ``S_bb``.

    Parameters
    ----------
    codes : ndarray
        Integer outcome map, shape (ny, nx).
    n : int
        Box size in cells.

    Returns
    -------
    S_b, S_bb : float
        Entropies in nats.
    frac_boundary : float
        Fraction of boxes that hold more than one outcome.
    """
    ny, nx = codes.shape
    ny, nx = ny - ny % n, nx - nx % n
    c = codes[:ny, :nx].reshape(ny // n, n, nx // n, n)
    c = c.transpose(0, 2, 1, 3).reshape(-1, n * n)
    ent = np.zeros(c.shape[0])
    multi = np.zeros(c.shape[0], bool)
    for k in np.unique(codes):
        p = (c == k).mean(axis=1)
        nz = p > 0
        ent[nz] -= p[nz] * np.log(p[nz])
        multi |= (p > 0) & (p < 1)
    S_b = ent.mean()
    S_bb = ent[multi].mean() if multi.any() else 0.0
    return S_b, S_bb, multi.mean()


def uncertainty_fraction(codes_minus, codes_mid, codes_plus):
    """Fraction of points whose outcome changes under ``+- delta``."""
    return np.mean((codes_minus != codes_mid) | (codes_plus != codes_mid))


def fit_power_law(x, y):
    """Least-squares slope and intercept of ``log y`` against ``log x``.

    Points with ``y = 0`` are dropped.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = y > 0
    if ok.sum() < 2:
        return np.nan, np.nan
    p = np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)
    return p[0], p[1]


def survival(times, t_grid):
    """Fraction of trajectories with exit time larger than each t."""
    t = np.sort(np.asarray(times))
    return 1 - np.searchsorted(t, t_grid, side="right") / t.size


def escape_rate(times, t_lo, t_hi):
    """Exponential escape rate from the tail ``t_lo <= t <= t_hi``.

    Fits ``log P(T > t)`` with a straight line over the window and
    returns ``kappa`` (s^-1), the negative of its slope.
    """
    tg = np.linspace(t_lo, t_hi, 50)
    P = survival(times, tg)
    ok = P > 0
    if ok.sum() < 5:
        return np.nan
    return -np.polyfit(tg[ok], np.log(P[ok]), 1)[0]


def wilson(k, n, z=1.96):
    """Wilson score interval of a binomial proportion ``k / n``."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h
