"""Stable and unstable manifolds of the cell boundary, and lobe areas.

The surface ``z = 0`` and the cell bottom ``z = D`` are invariant
lines. On each of them the flow has one hyperbolic trajectory near
``x = D``: on the surface it repels along the surface and attracts from
below, at the bottom it attracts along the bottom and repels upward.
The unstable manifold of the bottom trajectory and the stable manifold
of the surface trajectory coincide (the line ``x = D``) when
``eps = 0`` and intersect transversally when ``eps > 0``. Consecutive
primary intersection points (pips) bound a lobe whose area is
compared with the Melnikov prediction of :mod:`theory`.
"""

import numpy as np

from .flow import rk4_tracers


def hyperbolic_x(cfg, t, on_surface, n_periods=6, dt=0.1):
    """Position ``x`` of a boundary hyperbolic trajectory at time ``t``.

    On the surface the trajectory repels along ``x``, so it is found by
    integrating backward from ``t + n_periods T``; at the bottom it
    attracts and is found by integrating forward from
    ``t - n_periods T``.
    """
    x = np.array([cfg.D])
    if on_surface:
        z = np.array([0.0])
        x, _ = rk4_tracers(cfg, x, z, t + n_periods * cfg.period, t, dt)
    else:
        z = np.array([cfg.D])
        x, _ = rk4_tracers(cfg, x, z, t - n_periods * cfg.period, t, dt)
    return float(x[0])


def manifold(cfg, t0, kind, T=None, n0=2000, dt=0.1, ds=0.05, iters=10):
    """Polyline of a manifold at time ``t0``.

    Parameters
    ----------
    kind : {"u", "s"}
        ``"u"``: unstable manifold of the bottom trajectory (integrated
        forward); ``"s"``: stable manifold of the surface trajectory
        (integrated backward).
    T : float
        Integration time (s); default two pulsation periods.
    n0 : int
        Initial number of points, spaced logarithmically in distance
        from the hyperbolic trajectory (1e-9 D to 1e-2 D).
    ds : float
        Largest allowed spacing of the final polyline (m); gaps are
        filled by integrating intermediate seeds.

    Returns
    -------
    x, z : ndarray
        Points of the manifold, ordered from the hyperbolic trajectory.
    """
    D = cfg.D
    T = 2 * cfg.period if T is None else T
    if kind == "u":
        ts = t0 - T
        xh = hyperbolic_x(cfg, ts, False)

        def seed(s):
            return np.full_like(s, xh), D - D * 10.0 ** s
    else:
        ts = t0 + T
        xh = hyperbolic_x(cfg, ts, True)

        def seed(s):
            return np.full_like(s, xh), D * 10.0 ** s

    def run(s):
        xs, zs = seed(s)
        return rk4_tracers(cfg, xs, zs, ts, t0, dt)

    s = np.linspace(-9, -2, n0)
    x, z = run(s)
    for _ in range(iters):
        gap = np.where(np.hypot(np.diff(x), np.diff(z)) > ds)[0]
        if gap.size == 0:
            break
        sm = 0.5 * (s[gap] + s[gap + 1])
        xm, zm = run(sm)
        s = np.insert(s, gap + 1, sm)
        x = np.insert(x, gap + 1, xm)
        z = np.insert(z, gap + 1, zm)
    return x, z


def intersections(ax, az, bx, bz):
    """Crossings of two polylines.

    Returns
    -------
    ndarray
        Rows ``(i, j, x, z)``: fractional index along the first and the
        second polyline and the crossing point.
    """
    out = []
    qx, qz = bx[:-1], bz[:-1]
    sx, sz = np.diff(bx), np.diff(bz)
    lo_x, hi_x = np.minimum(bx[:-1], bx[1:]), np.maximum(bx[:-1], bx[1:])
    lo_z, hi_z = np.minimum(bz[:-1], bz[1:]), np.maximum(bz[:-1], bz[1:])
    for i in range(len(ax) - 1):
        px, pz = ax[i], az[i]
        rx, rz = ax[i + 1] - px, az[i + 1] - pz
        cand = np.where((hi_x >= min(px, px + rx)) & (lo_x <= max(px, px + rx))
                        & (hi_z >= min(pz, pz + rz))
                        & (lo_z <= max(pz, pz + rz)))[0]
        if cand.size == 0:
            continue
        den = rx * sz[cand] - rz * sx[cand]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((qx[cand] - px) * sz[cand] - (qz[cand] - pz) * sx[cand]) \
                / den
            u = ((qx[cand] - px) * rz - (qz[cand] - pz) * rx) / den
        ok = (den != 0) & (t >= 0) & (t < 1) & (u >= 0) & (u < 1)
        for k in np.where(ok)[0]:
            out.append((i + t[k], cand[k] + u[k], px + t[k] * rx,
                        pz + t[k] * rz))
    return np.array(sorted(out)).reshape(-1, 4)


def primary_pips(P):
    """Rows of ``P`` that are primary intersection points.

    A pip ``p`` is primary if no other pip lies both on the unstable
    segment from the bottom trajectory to ``p`` and on the stable
    segment from the surface trajectory to ``p``.
    """
    keep = []
    for k, p in enumerate(P):
        other = np.delete(P, k, axis=0)
        if not np.any((other[:, 0] < p[0]) & (other[:, 1] < p[1])):
            keep.append(k)
    return P[keep]


def _segment(x, z, f0, f1):
    """Polyline between fractional indices ``f0 < f1``."""
    idx = np.arange(len(x))
    k0, k1 = int(np.floor(f0)) + 1, int(np.floor(f1))
    xs = np.r_[np.interp(f0, idx, x), x[k0:k1 + 1], np.interp(f1, idx, x)]
    zs = np.r_[np.interp(f0, idx, z), z[k0:k1 + 1], np.interp(f1, idx, z)]
    return xs, zs


def lobe_polygon(u, s, p, q):
    """Boundary of the lobe between pips ``p`` and ``q``."""
    xu, zu = _segment(u[0], u[1], *sorted((p[0], q[0])))
    xs, zs = _segment(s[0], s[1], *sorted((p[1], q[1])))
    if np.hypot(xu[-1] - xs[-1], zu[-1] - zs[-1]) < \
            np.hypot(xu[-1] - xs[0], zu[-1] - zs[0]):
        xs, zs = xs[::-1], zs[::-1]
    return np.r_[xu, xs], np.r_[zu, zs]


def polygon_area(x, z):
    """Area of a simple polygon (shoelace formula)."""
    return 0.5 * abs(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1)))


def lobes(cfg, t0=0.0, ds=None):
    """Manifolds, primary pips and the areas of the primary lobes.

    Returns
    -------
    dict
        ``ux, uz, sx, sz`` (manifolds), ``pips`` (primary pips, rows
        ``(i, j, x, z)``), ``areas`` (areas of the lobes between
        consecutive primary pips, ordered along the unstable manifold)
        and ``polys`` (their boundaries).
    """
    ds = 0.05 * cfg.D / 30.0 if ds is None else ds
    ux, uz = manifold(cfg, t0, "u", ds=ds)
    sx, sz = manifold(cfg, t0, "s", ds=ds)
    P = intersections(ux, uz, sx, sz)
    prim = primary_pips(P) if len(P) else P
    areas, polys = [], []
    for p, q in zip(prim[:-1], prim[1:]):
        px, pz = lobe_polygon((ux, uz), (sx, sz), p, q)
        areas.append(polygon_area(px, pz))
        polys.append((px, pz))
    return dict(ux=ux, uz=uz, sx=sx, sz=sz, pips=prim,
                areas=np.array(areas), polys=polys)
