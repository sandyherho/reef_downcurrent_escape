"""Physical and numerical parameters, strategies and outcomes.

All quantities are SI except gas volumes, which are given in liters
at surface pressure ("surface liters", the unit a diver reads from a
gas plan). Depth ``z`` is positive downward from the sea surface,
``x`` is the distance offshore from the wall face and ``y`` the
distance along the wall from the center of the downcurrent.

The baseline is a recreational diver in tropical water (3 mm wetsuit,
12 L cylinder at 100 bar, i.e. 1200 surface liters) who meets a
1 m s^-1 downcurrent at 12 m on a vertical reef wall. For divers, gas
is reported in bar on a 12 L cylinder (:func:`to_bar`) and buoyancy in
kilograms (1 L of gas lifts about 1 kg).
"""

from dataclasses import dataclass, replace

import numpy as np

RHO = 1025.0               # density of sea water (kg m^-3)
G = 9.81                   # gravitational acceleration (m s^-2)
P_ATM = 101325.0           # surface pressure (Pa)
H_ATM = P_ATM / (RHO * G)  # depth of one atmosphere of sea water (m)
LITER = 1e-3               # m^3
MINUTE = 60.0


@dataclass(frozen=True)
class Config:
    """Configuration of the flow and of the divers.

    Attributes
    ----------
    D : float
        Depth of the circulation cells (m); each cell is ``D`` wide, so
        the wall cell spans ``0 <= x <= D`` and the offshore cell
        ``D <= x <= 2 D``.
    U0 : float
        Peak speed of the steady cells (m s^-1).
    eps : float
        Pulsation amplitude (displacement of the cell boundary, in
        units of ``D``).
    period : float
        Pulsation period (s).
    delta : float
        Decay depth of the circulation below the cells (units of
        ``D``).
    Ly : float
        Along-wall half-width of the downcurrent (m); the flow decays
        as ``sech^2(y / Ly)``.
    mass : float
        Mass of diver and equipment (kg).
    Cm : float
        Added-mass coefficient.
    CdA : float
        Drag area (drag coefficient times frontal area) (m^2).
    S : float
        Compressible gas carried by diver and equipment (wetsuit cells
        and buoyancy compensator), in surface liters.
    S_bcd0 : float
        Part of ``S`` that sits in the buoyancy compensator (surface
        liters) and can be vented.
    z_neutral : float
        Depth at which the diver is neutrally buoyant before any
        compensator change (m).
    V_swim : float
        Steady still-water fin speed at full effort (m s^-1).
    t_react : float
        Time to recognize the downcurrent and start a strategy (s).
    t_delay : float
        Perceptual delay of buoyancy control (s): the diver acts on the
        vertical velocity of ``t_delay`` seconds earlier.
    q_inflate : float
        Inflation rate of the low-pressure inflator (surface liters
        per s).
    q_vent : float
        Venting rate of the dump valve (liters at ambient pressure
        per s).
    V_bcd_max : float
        Volume of the buoyancy compensator at which its over-pressure
        valve opens (liters at ambient pressure).
    w_inflate, w_vent : float
        Control thresholds (m s^-1): inflate when sinking faster than
        ``w_inflate``, vent when rising faster than ``w_vent``.
    w_smooth : float
        Width (m s^-1) of a smooth (logistic) version of the switching
        rules; 0 keeps the on/off rules.
    bcd_law : str
        Compensator law: ``"threshold"`` (inflate when sinking faster
        than ``w_inflate``, vent when rising faster than ``w_vent``) or
        ``"pd"`` (inflation rate ``K_p w(t - tau) + K_d w'(t - tau)``,
        limited by the inflator and the dump valve).
    K_p, K_d : float
        Gains of the ``"pd"`` law: surface liters per meter of depth
        and per m s^-1 of vertical speed.
    bl_delta, bl_z0 : float
        Thickness (m) and roughness length (m) of the log-law boundary
        layer on the reef face; ``bl_delta = 0`` switches it off.
    pulse_bw, pulse_modes : float, int
        Relative bandwidth and number of components of the irregular
        pulsation; ``pulse_bw = 0`` keeps the sinusoid.
    turb_I, turb_Lmax, turb_Lmin, turb_modes, turb_wall : float, int
        Turbulence intensity (rms velocity per component over ``U0``),
        largest and smallest eddy sizes (m), number of Fourier modes and
        wall damping length (m); ``turb_I = 0`` switches it off.
    sea_seed : int
        Seed of the random realizations of the realistic sea.
    cyl_volume : float
        Internal volume of the cylinder (L), for gas in bar.
    gas0 : float
        Gas in the cylinder when the event starts (surface liters).
    sac : float
        Surface air consumption at rest (surface liters per s).
    k_work : float
        Extra consumption at full fin effort, relative to rest.
    z_safe : float
        Depth above which the diver has reached the safety-stop band
        and is counted as escaped (m).
    z_max : float
        Depth limit (m); deeper is the outcome "too deep".
    w_rapid : float
        Ascent speed that counts as uncontrolled (m s^-1).
    dz_rapid : float
        Uninterrupted ascent faster than ``w_rapid`` over this depth
        range (m) is the outcome "rapid ascent".
    y_out : float
        Along-wall distance (m) beyond which the diver has left the
        downcurrent sideways.
    z_strict, w_strict, dz_strict, gas_strict : float
        Strict escape: an escape counts as strict if the diver leaves
        no deeper than ``z_strict`` (m), never rises faster than
        ``w_strict`` (m s^-1) without a pause over more than
        ``dz_strict`` (m), and keeps at least ``gas_strict`` surface
        liters. These limits do not end a run; they grade escapes.
    t_max : float
        Length of a run (s); divers still inside are "unresolved".
    dt : float
        Time step (s).
    """

    D: float = 30.0
    U0: float = 1.0
    eps: float = 0.25
    period: float = 80.0
    delta: float = 0.2
    Ly: float = 25.0
    mass: float = 100.0
    Cm: float = 0.5
    CdA: float = 0.2
    S: float = 12.0
    S_bcd0: float = 5.0
    z_neutral: float = 12.0
    V_swim: float = 0.8
    t_react: float = 5.0
    t_delay: float = 3.0
    q_inflate: float = 1.0
    q_vent: float = 3.0
    V_bcd_max: float = 15.0
    w_inflate: float = 0.1
    w_vent: float = 0.15
    w_smooth: float = 0.0
    bcd_law: str = "threshold"
    bl_delta: float = 0.0
    bl_z0: float = 0.05
    pulse_bw: float = 0.0
    pulse_modes: int = 8
    turb_I: float = 0.0
    turb_Lmax: float = 10.0
    turb_Lmin: float = 0.5
    turb_modes: int = 32
    turb_wall: float = 1.0
    sea_seed: int = 7
    cyl_volume: float = 12.0
    K_p: float = 0.0
    K_d: float = 0.0
    gas0: float = 1200.0
    sac: float = 20.0 / MINUTE
    k_work: float = 3.0
    z_safe: float = 5.0
    z_max: float = 40.0
    w_rapid: float = 0.3
    dz_rapid: float = 6.0
    y_out: float = 50.0
    z_strict: float = 18.0
    w_strict: float = 10.0 / MINUTE
    dz_strict: float = 3.0
    gas_strict: float = 500.0
    t_max: float = 600.0
    dt: float = 0.1

    def with_(self, **kw):
        """Copy with some attributes changed."""
        return replace(self, **kw)

    def realistic(self, **kw):
        """Copy with the realistic sea of :data:`REALISTIC` switched on."""
        return replace(self, **{**REALISTIC, **kw})

    def to_bar(self, liters):
        """Surface liters of gas as cylinder pressure (bar)."""
        return np.asarray(liters, float) / self.cyl_volume

    @property
    def omega(self):
        """Angular frequency of the pulsation (s^-1)."""
        return 2 * np.pi / self.period

    @property
    def omega_hat(self):
        """Pulsation frequency in units of the advective rate U0 / D."""
        return self.omega * self.D / self.U0

    @property
    def volume(self):
        """Displaced volume of the diver (m^3), from neutral buoyancy."""
        return self.mass / RHO

    @property
    def m_eff(self):
        """Mass plus added mass (kg)."""
        return self.mass + self.Cm * RHO * self.volume

    @property
    def thrust(self):
        """Fin thrust at full effort (N): drag at the speed ``V_swim``."""
        return 0.5 * RHO * self.CdA * self.V_swim ** 2

    @property
    def phi(self):
        """Swimmer number V_swim / U0."""
        return self.V_swim / self.U0

    @property
    def bo(self):
        """Boyle number: weight of the compressible gas over peak drag."""
        return RHO * G * self.S * LITER / (0.5 * RHO * self.CdA *
                                           self.U0 ** 2)


# Strategies. Every active strategy starts after ``t_react``.
STRATEGIES = {
    0: ("S0", "passive", "no fin effort, no compensator change"),
    1: ("S1", "swim up", "full effort up, paused when rising too fast"),
    2: ("S2", "compensator", "inflate when sinking, vent when rising"),
    3: ("S3", "swim along wall", "full effort along the wall"),
    4: ("S4", "swim offshore", "full effort away from the wall"),
    5: ("S5", "along wall + compensator", "S3 and S2 together"),
}
SWIM_DIR = {0: None, 1: (0.0, 0.0, -1.0), 2: None, 3: "along",
            4: (1.0, 0.0, 0.0), 5: "along"}
USES_BCD = {0: False, 1: False, 2: True, 3: False, 4: False, 5: True}

# The realistic sea: a reef boundary layer 3 m thick with 5 cm
# roughness, pulsing with 20% relative bandwidth, and turbulence of 15%
# intensity with eddies from 10 m down to 0.5 m (diver size).
REALISTIC = dict(bl_delta=3.0, bl_z0=0.05, pulse_bw=0.2, turb_I=0.15)

# Outcomes (exit codes).
UNRESOLVED, UP, SIDE, OFF, DEEP, RAPID, GAS = range(7)
OUTCOMES = {
    UNRESOLVED: "unresolved",
    UP: "escaped upward",
    SIDE: "escaped along the wall",
    OFF: "escaped offshore",
    DEEP: "too deep",
    RAPID: "rapid ascent",
    GAS: "out of gas",
}
BAD = (DEEP, RAPID, GAS)
GOOD = (UP, SIDE, OFF)
STRICT_RULE = ("escape no deeper than 18 m, no ascent faster than "
               "10 m/min over more than 3 m, at least 42 bar left "
               "(500 L in a 12 L cylinder)")

# Release region of the ensembles: on the wall face, inside the
# downcurrent.
REL_X = (1.0, 6.0)
REL_Z = (6.0, 14.0)
REL_Y = (-12.5, 12.5)

# Basin maps: plane y = 0, pulsation phase 0.
BASIN_X = (0.5, 49.5)
BASIN_Z = (5.5, 39.5)

# Phase diagram.
PHASE_PHI = np.round(np.arange(0.2, 1.61, 0.2), 2)
PHASE_S = np.array([4.0, 8.0, 12.0, 16.0, 20.0, 24.0])
