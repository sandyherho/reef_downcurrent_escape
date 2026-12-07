"""Closed-form results: lobe transport and the Boyle instability.

Melnikov analysis
-----------------
Without pulsation the cell boundary ``X = 1`` is a heteroclinic orbit
from the hyperbolic point at the cell bottom to the one at the
surface, along which ``Z(s) = (2/pi) arctan(exp(-pi s))`` in the
advective time ``s = U0 t / D``. To first order in ``eps`` the signed
distance between the broken stable and unstable manifolds is
proportional to the Melnikov function

    M(s0) = -eps * Om * sech(Om / 2) * cos(Om s0),  Om = omega D / U0,

whose simple zeros prove that the cells exchange water through lobes
for every small ``eps > 0``. Each lobe has the area

    mu = 2 eps sech(Om / 2) D^2,

and one lobe crosses in each direction per pulsation period.

Boyle instability
-----------------
The net downward force on a diver with ``S`` surface liters of
compressible gas, neutral at depth ``z_n``, is

    B(z) = rho g S [1 / (1 + z_n / H) - 1 / (1 + z / H)],

with ``H`` the depth of one atmosphere. ``dB/dz > 0``: the deeper the
diver, the heavier, so neutral buoyancy is an unstable equilibrium.
"""

import numpy as np
from scipy.optimize import brentq

from .params import G, H_ATM, LITER, RHO


def heteroclinic_z(s):
    """Depth (in units of D) on the unperturbed cell boundary."""
    return 2 / np.pi * np.arctan(np.exp(-np.pi * np.asarray(s)))


def melnikov(s0, eps, om):
    """Melnikov function M(s0) (dimensionless, first order in eps)."""
    return -eps * om / np.cosh(om / 2) * np.cos(om * np.asarray(s0))


def melnikov_quadrature(s0, eps, om, smax=12.0, n=40001):
    """Melnikov function by direct quadrature along the orbit.

    Integrates the Poisson bracket ``{psi0, psi1}`` of the
    dimensionless streamfunctions along ``X = 1``; used to check
    :func:`melnikov`.
    """
    s = np.linspace(-smax, smax, n)
    Z = heteroclinic_z(s)
    br = -np.pi * np.sin(np.pi * Z) * np.cos(np.pi * Z)
    s0 = np.atleast_1d(s0)
    out = [np.trapezoid(br * eps * np.sin(om * (s + v)), s) for v in s0]
    return np.array(out)


def lobe_area(eps, om, D=1.0):
    """Area of one lobe, ``2 eps sech(Om/2) D^2``."""
    return 2 * eps / np.cosh(om / 2) * D ** 2


def mean_exchange_rate(eps, om, D, U0):
    """Area exchanged between the cells per unit time (m^2 s^-1)."""
    period = 2 * np.pi / om * D / U0
    return lobe_area(eps, om, D) / period


def optimal_omega():
    """Pulsation frequency Om that maximizes the exchange rate.

    Solves ``d/dOm [Om sech(Om/2)] = 0``, i.e. ``(Om/2) tanh(Om/2) = 1``.
    """
    return 2 * brentq(lambda v: v * np.tanh(v) - 1.0, 0.5, 3.0)


def net_sinking_force(z, S, z_n, dS=0.0):
    """Net downward force (N) with ``S + dS`` surface liters of gas.

    Parameters
    ----------
    z : array_like
        Depth (m).
    S : float
        Compressible gas at neutral trim (surface liters).
    z_n : float
        Depth of neutral buoyancy at trim (m).
    dS : array_like
        Gas added to (positive) or vented from (negative) the
        compensator (surface liters).
    """
    z = np.asarray(z)
    return RHO * G * LITER * (S / (1 + z_n / H_ATM)
                              - (S + dS) / (1 + z / H_ATM))


def boyle_stiffness(z, S):
    """dB/dz (N m^-1); positive values mean the depth is unstable."""
    return RHO * G * LITER * S / (H_ATM * (1 + np.asarray(z) / H_ATM) ** 2)


def boyle_growth_rate(z, S, m_eff):
    """Initial e-folding rate of a departure from neutral depth (s^-1).

    The diver starts at rest, where quadratic drag vanishes to first
    order, so ``m_eff zeta'' = (dB/dz) zeta`` and the rate is
    ``sqrt((dB/dz) / m_eff)``.
    """
    return np.sqrt(boyle_stiffness(z, S) / m_eff)


def terminal_speed(force, CdA):
    """Speed (m s^-1) at which quadratic drag balances a force (N)."""
    return np.sqrt(2 * np.abs(force) / (RHO * CdA))


def stall_depth(S, z_n, V_swim, CdA, U0=0.0):
    """Depth below which straight-up finning cannot overcome sinking.

    Full-effort thrust ``T = 0.5 rho CdA V_swim^2`` balances the net
    sinking force plus the drag of a downward current ``U0``
    (``0.5 rho CdA U0^2``). Returns ``inf`` if no such depth exists.
    """
    T = 0.5 * RHO * CdA * (V_swim ** 2 - U0 ** 2)
    if T <= 0:
        return 0.0
    Bmax = RHO * G * LITER * S / (1 + z_n / H_ATM)
    if T >= Bmax:
        return np.inf
    inv = (Bmax - T) / (RHO * G * LITER * S)
    return H_ATM * (1 / inv - 1)
