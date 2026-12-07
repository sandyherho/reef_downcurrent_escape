"""Reduced model of sideways escape: a race between two clocks.

A diver who swims along the wall (strategy S3) leaves the downcurrent
if the along-wall distance ``y_out`` is covered before the depth limit
``z_max`` is passed. The reduced model keeps three ingredients of the
full model and drops the rest:

1. The downward water velocity at the diver, ``g(y) w(x0, z, t)``, with
   the distance from the wall frozen at its release value.
2. Boyle's law, through the net sinking force ``B(z)``.
3. The coupling of swimming and sinking through quadratic drag. In a
   steady balance the slip velocity ``r`` of the diver relative to the
   water satisfies

       0.5 rho CdA |r| r = (T, B),

   so ``|r| = (F / (0.5 rho CdA))^(1/2)`` with ``F = (T^2 + B^2)^(1/2)``
   and the slip is split in the proportions ``T : B``. Swimming at
   full thrust ``T`` therefore slows the Boyle sinking: for ``T >> B``
   the sinking slip is close to ``B / (0.5 rho CdA V_swim)`` instead of
   ``(2B / (rho CdA))^(1/2)``.

Inertia, added mass, the horizontal drift and the pulsation phase of the
water's acceleration are neglected. Integrating the two equations
without stopping gives the time ``t_side`` at which ``|y|`` first
exceeds ``y_out`` and the time ``t_deep`` at which ``z`` first exceeds
``z_max``. Their ratio is the race number

    Pi = t_side / t_deep ,

with ``Pi < 1`` predicting escape. ``Pi = 0`` if the diver never passes
the depth limit and ``Pi = inf`` if it never leaves sideways.
"""

import numpy as np

from . import theory as th
from .flow import along_wall, velocity_2d
from .params import RHO


def race_times(cfg, Y0, t0, V_swim, S, coupled=True, dt=0.1, t_max=None):
    """Times to leave sideways and to pass the depth limit.

    Parameters
    ----------
    cfg : Config
    Y0 : ndarray
        Initial diver states, shape (8, n); only ``x, y, z`` are used.
    t0 : ndarray
        Release times (s).
    V_swim : float
        Fin speed (m s^-1).
    S : float
        Compressible gas (surface liters).
    coupled : bool
        Couple swimming and sinking through quadratic drag; if False the
        diver swims at ``V_swim`` and sinks at the still-water terminal
        speed, independently.
    dt : float
        Time step of the explicit Euler integration (s).
    t_max : float, optional
        Horizon (s); default ``cfg.t_max``.

    Returns
    -------
    t_side, t_deep : ndarray
        First-passage times (s); ``inf`` if not reached.
    """
    t_max = cfg.t_max if t_max is None else t_max
    x0 = np.array(Y0[0], float)
    y = np.array(Y0[1], float)
    z = np.array(Y0[2], float)
    t0 = np.broadcast_to(np.asarray(t0, float), x0.shape)
    sgn = np.where(y < 0, -1.0, 1.0)
    n = x0.size
    t_side = np.full(n, np.inf)
    t_deep = np.full(n, np.inf)
    half = 0.5 * RHO * cfg.CdA
    t = 0.0
    while t < t_max:
        on = t >= cfg.t_react
        g, _ = along_wall(cfg, y)
        _, w = velocity_2d(cfg, x0, z, t0 + t)
        B = th.net_sinking_force(z, S, cfg.z_neutral)
        T = half * V_swim ** 2 if on else 0.0
        if coupled:
            F = np.sqrt(T * T + B * B) + 1e-12
            r = np.sqrt(F / half)
            vy, wr = T / F * r, B / F * r
        else:
            vy = np.full(n, V_swim if on else 0.0)
            wr = np.sign(B) * np.sqrt(np.abs(B) / half)
        z = z + dt * (g * w + wr)
        y = y + dt * sgn * vy
        t += dt
        t_side = np.where(np.isinf(t_side) & (np.abs(y) > cfg.y_out), t,
                          t_side)
        t_deep = np.where(np.isinf(t_deep) & (z > cfg.z_max), t, t_deep)
        if np.all(np.isfinite(t_side)):
            break
    return t_side, t_deep


def race_number(t_side, t_deep):
    """``Pi = t_side / t_deep`` with the conventions of the module."""
    with np.errstate(divide="ignore", invalid="ignore"):
        Pi = np.where(np.isinf(t_deep), 0.0, t_side / t_deep)
    return np.where(np.isinf(t_side) & np.isinf(t_deep), np.inf, Pi)
