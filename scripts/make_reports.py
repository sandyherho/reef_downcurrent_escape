"""Write every number quoted in the README to outputs/reports/results.txt.

Needs the caches of all compute scripts.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape import theory as th  # noqa: E402
from reef_downcurrent_escape.diagnostics import survival, wilson  # noqa
from reef_downcurrent_escape.io import load_cache, write_report  # noqa
from reef_downcurrent_escape.params import (G, GOOD, OUTCOMES, RHO,  # noqa
                                            STRATEGIES, STRICT_RULE,
                                            Config)

STRICT = STRICT_RULE


def orders(e):
    """Observed orders of convergence between successive halvings."""
    e = np.asarray(e)
    return np.log2(e[:-1] / e[1:])


def fmt(a, f="%.1e"):
    return ", ".join(f % v for v in np.atleast_1d(a))


def main():
    cfg = Config()
    L = ["Results of the reef-wall downcurrent model",
         "==========================================",
         "All values are outputs of an idealized model with no "
         "observational data.", ""]

    # ---------------------------------------------------------- setup
    tau = 1 / th.boyle_growth_rate(cfg.z_neutral, cfg.S, cfg.m_eff)
    L += ["Configuration", "-------------",
          "cells: depth and width D = %g m, peak speed U0 = %g m/s, "
          "pulsation eps = %g, period %g s (Om = omega D / U0 = %.2f; "
          "exchange rate is largest at Om* = %.2f)"
          % (cfg.D, cfg.U0, cfg.eps, cfg.period, cfg.omega_hat,
             th.optimal_omega()),
          "along-wall half-width Ly = %g m, lateral exit at |y| > %g m; "
          "decay below the cells over %g m"
          % (cfg.Ly, cfg.y_out, cfg.delta * cfg.D),
          "diver: m = %g kg, added mass %.0f kg, CdA = %g m^2, S = %g "
          "surface L (compensator part %g L), neutral at %g m"
          % (cfg.mass, cfg.m_eff - cfg.mass, cfg.CdA, cfg.S, cfg.S_bcd0,
             cfg.z_neutral),
          "fins: V_swim = %g m/s, thrust %.1f N (%.1f kg); drag at U0 = "
          "%.1f N (%.1f kg); swimmer number Phi = %.2f, Boyle number Bo "
          "= %.2f"
          % (cfg.V_swim, cfg.thrust, cfg.thrust / G,
             0.5 * RHO * cfg.CdA * cfg.U0 ** 2,
             0.5 * RHO * cfg.CdA * cfg.U0 ** 2 / G, cfg.phi, cfg.bo),
          "Boyle e-folding time at the neutral depth: %.1f s" % tau,
          "net sinking force at 20 / 30 / 40 m: %s N (%s kg)"
          % (fmt(th.net_sinking_force([20, 30, 40], cfg.S, cfg.z_neutral),
                 "%.1f"),
             fmt(th.net_sinking_force([20, 30, 40], cfg.S, cfg.z_neutral)
                 / G, "%.2f")),
          "still-water sinking speed at 20 / 30 / 40 m: %s m/s"
          % fmt(th.terminal_speed(th.net_sinking_force(
              [20, 30, 40], cfg.S, cfg.z_neutral), cfg.CdA), "%.2f"),
          "gas: %g surface L at the start (%g bar in a %g L cylinder), "
          "%g L/min at rest (%.2f bar/min at the surface), x%g at full "
          "effort; reaction time %g s, compensator delay %g s"
          % (cfg.gas0, cfg.to_bar(cfg.gas0), cfg.cyl_volume,
             cfg.sac * 60, cfg.to_bar(cfg.sac * 60), 1 + cfg.k_work,
             cfg.t_react, cfg.t_delay),
          "strict reserve: %g surface L = %.1f bar" % (
              cfg.gas_strict, cfg.to_bar(cfg.gas_strict)),
          "exits: up z < %g m, too deep z > %g m, rapid ascent faster "
          "than %g m/s over %g m, out of gas, |y| > %g m, x > %g m; "
          "runs of %g s with dt = %g s"
          % (cfg.z_safe, cfg.z_max, cfg.w_rapid, cfg.dz_rapid, cfg.y_out,
             2 * cfg.D, cfg.t_max, cfg.dt), ""]

    # ----------------------------------------------------------- flow
    f = load_cache("flow")
    mu = th.lobe_area(cfg.eps, cfg.omega_hat, cfg.D)
    k0 = int(np.argmin(np.abs(f["eps"] - cfg.eps)))
    rel = f["area_num"] / f["area_mel"] - 1
    t_out = f["t_out"]
    P = survival(t_out, np.array([1, 10, 30]) * cfg.period)
    L += ["Water (Fig. 2)", "--------------",
          "lobe area at eps = %g: manifolds %.1f m^2, Melnikov %.1f m^2 "
          "(%.1f%% of the wall cell)"
          % (cfg.eps, f["area_num"][k0], mu, 100 * mu / cfg.D ** 2),
          "relative difference manifolds/Melnikov - 1 for eps = %s: %s"
          % (fmt(f["eps"], "%g"), fmt(rel, "%+.1e")),
          "slope of log|difference| against log eps: %.2f"
          % np.polyfit(np.log(f["eps"]), np.log(np.abs(rel)), 1)[0],
          "max FTLE at phase 0: forward %.3f s^-1, backward %.3f s^-1"
          % (f["ftle_fw_0"].max(), f["ftle_bw_0"].max()),
          "water still in the wall cell after 1 / 10 / 30 periods: %s"
          % fmt(P, "%.3f"),
          "never left in %d periods: %.1f%%"
          % (round(float(f["t_end"]) / cfg.period),
             100 * np.isinf(t_out).mean()), ""]

    # -------------------------------------------------------- divers
    e = load_cache("ensembles")
    n = e["code_0"].size
    L += ["Divers, %d random releases per strategy (Fig. 3)" % n,
          "----------------------------------------------------"]
    for s in STRATEGIES:
        c = e["code_%d" % s]
        k = np.bincount(c, minlength=len(OUTCOMES))
        lo, hi = wilson(k, n)
        parts = ["%s %.3f [%.3f, %.3f]" % (OUTCOMES[o], k[o] / n, lo[o],
                                           hi[o])
                 for o in OUTCOMES if k[o] > 0]
        good = np.isin(c, GOOD)
        te = e["t_exit_%d" % s]
        L.append("%s %s: P_escape %.3f; %s"
                 % (STRATEGIES[s][0], STRATEGIES[s][1], good.mean(),
                    "; ".join(parts)))
        st = e["strict_%d" % s]
        ks = st.sum()
        lo_s, hi_s = wilson(ks, n)
        ze, gl = e["z_exit_%d" % s], e["gas_%d" % s]
        L.append("   strict escape %.3f [%.3f, %.3f]; escapes failing the "
                 "strict test by exit depth > %g m: %.3f, gas < %.0f bar: "
                 "%.3f, ascent rate: %.3f; median exit depth of escapes %s m"
                 % (ks / n, lo_s, hi_s, cfg.z_strict,
                    (good & (ze > cfg.z_strict)).mean(),
                    cfg.to_bar(cfg.gas_strict),
                    (good & (gl < cfg.gas_strict)).mean(),
                    (good & ~st & (ze <= cfg.z_strict)
                     & (gl >= cfg.gas_strict)).mean(),
                    "%.1f" % np.median(ze[good]) if good.any() else "-"))
        t_good = "%.0f" % np.median(te[good]) if good.any() else "-"
        g_good = ("%.0f" % cfg.to_bar(np.median(e["gas_%d" % s][good]))
                  if good.any() else "-")
        L.append("   median time to outcome %.0f s (escapes %s s); "
                 "median deepest depth %.1f m; median gas left at escape "
                 "%s bar" % (np.median(te), t_good,
                             np.median(e["z_max_%d" % s]), g_good))
    L.append("")

    L += ["Without compressible gas (S = 0, no Boyle feedback; Fig. 3d)",
          "-------------------------------------------------------------"]
    for s in STRATEGIES:
        c = e["code_nb_%d" % s]
        k = np.bincount(c, minlength=len(OUTCOMES)) / c.size
        L.append("%s: P_escape %.3f, strict %.3f; %s" % (
            STRATEGIES[s][0], np.isin(c, GOOD).mean(),
            e["strict_nb_%d" % s].mean(),
            "; ".join("%s %.3f" % (OUTCOMES[o], k[o]) for o in OUTCOMES
                      if k[o] > 0)))
    L.append("")

    # ---------------------------------------------------------- race
    rc = load_cache("race")
    ph = load_cache("phase")
    esc3 = np.isin(ph["code"][:, :, 3], GOOD)
    L += ["Race number of sideways escape, S3 (Fig. 5a, 5b)",
          "--------------------------------------------------"]
    for key, name in (("Pi", "drag-coupled"),
                      ("Pi_uncoupled", "uncoupled")):
        Pi = rc[key]
        acc = np.mean((Pi < 1) == esc3)
        pred = (Pi < 1).mean(axis=-1)
        err = np.abs(pred - esc3.mean(axis=-1))
        L.append("%s: rule Pi < 1 matches the full-model outcome for %.1f%% "
                 "of %d divers; per-cell escape probability error: mean "
                 "%.3f, max %.3f" % (name, 100 * acc, esc3.size, err.mean(),
                                     err.max()))
    Pi = rc["Pi"].ravel()
    e3 = esc3.ravel()
    for a_, b_ in ((0.8, 0.9), (0.9, 0.95), (0.95, 1.0), (1.0, 1.05)):
        sel = (Pi > a_) & (Pi <= b_)
        L.append("   %.2f < Pi <= %.2f: n = %d, P_escape = %.3f"
                 % (a_, b_, sel.sum(), e3[sel].mean()))
    k50 = None
    for a_ in np.arange(0.80, 1.20, 0.01):
        sel = (Pi > a_) & (Pi <= a_ + 0.01)
        if sel.sum() > 30 and e3[sel].mean() < 0.5:
            k50 = a_
            break
    L.append("   escape probability first falls below 0.5 at Pi = %.2f"
             % k50 if k50 is not None else "   no 50%% crossing found")
    L.append("")

    # ---------------------------------------------------- robustness
    rb = load_cache("robustness")
    L += ["Uncertainty exponent against time step and control rule "
          "(Fig. 5c, 5d)",
          "-------------------------------------------------------------"
          "-----------",
          "%d random release points; deltas %s m"
          % (2000, fmt(rb["deltas"], "%g"))]
    for s in rb["strategies"]:
        s = int(s)
        for j, name in enumerate(("on/off", "smooth")):
            al = [float(rb["alpha_%d_%d_%d" % (s, i, j)])
                  for i in range(len(rb["dts"]))]
            L.append("%s %s rules, dt = %s s: alpha = %s" % (
                STRATEGIES[s][0], name, fmt(rb["dts"], "%g"),
                fmt(al, "%.2f")))
    L.append("")

    # ------------------------------------------------ delays, reaction
    dl = load_cache("delays")
    rt = load_cache("reacts")
    L += ["Control delay and reaction time (Fig. 8)",
          "----------------------------------------",
          "control delay t_delay = %s s; 4000 releases per outcome, 1500 "
          "release points and smooth rules per exponent"
          % fmt(dl["delays"], "%g")]
    nd = len(dl["delays"])
    for s in (1, 2, 5):
        L.append("%s: P_escape = %s; P_strict = %s" % (
            STRATEGIES[s][0],
            fmt([dl["P_%d_%d" % (s, i)][list(GOOD)].sum()
                 for i in range(nd)], "%.3f"),
            fmt([dl["Pstrict_%d_%d" % (s, i)] for i in range(nd)], "%.3f")))
    for s in (1, 2):
        al = [float(dl["alpha_%d_%d" % (s, i)]) for i in range(nd)]
        L.append("%s: alpha = %s (mean %.2f)" % (
            STRATEGIES[s][0], fmt(al, "%.2f"), np.mean(al)))
    nr = len(rt["reacts"])
    L.append("reaction time t_react = %s s" % fmt(rt["reacts"], "%g"))
    for s in STRATEGIES:
        L.append("%s: P_escape = %s; P_strict = %s" % (
            STRATEGIES[s][0],
            fmt([rt["P_%d_%d" % (s, i)][list(GOOD)].sum()
                 for i in range(nr)], "%.3f"),
            fmt([rt["Pstrict_%d_%d" % (s, i)] for i in range(nr)], "%.3f")))
    L.append("race rule at Phi = %g, S = %g L, 500 releases: accuracy = %s;"
             " P_full = %s; fraction Pi < 1 = %s" % (
                 cfg.phi, cfg.S,
                 fmt([rt["race_acc_%d" % i] for i in range(nr)], "%.3f"),
                 fmt([rt["race_full_%d" % i] for i in range(nr)], "%.3f"),
                 fmt([rt["race_pred_%d" % i] for i in range(nr)], "%.3f")))
    L.append("")

    # ------------------------------------------- delayed depth control
    st = load_cache("stability")
    hv = load_cache("hover")
    pm = load_cache("pd_map")
    best = st["best"]
    tA = st["t_area"]
    j3 = int(np.argmin(np.abs(tA - 3.0)))
    sv = st["solvers"]
    L += ["Linear stability of delayed buoyancy control (Fig. 9)",
          "-----------------------------------------------------",
          "Boyle stiffness kappa = %.3f N/m, beta = %.3f N per surface L, "
          "m_eff = %.0f kg; omega_B = %.4f s^-1, T_B = %.2f s"
          % (st["kappa"], st["beta"], st["m_eff"], st["omega_B"],
             1 / st["omega_B"]),
          "critical delay tau_c = sqrt(2) T_B = %.2f s" % st["tau_c"],
          "best PD law at tau = 3 s: P = %.3f, D = %.3f (K_p = %.3f L/m, "
          "K_d = %.3f L per m/s), slowest mode decays at %.4f s^-1"
          % (best[j3, 0], best[j3, 1], best[j3, 3], best[j3, 4],
             -best[j3, 2])]
    for tt in (1.0, 3.0, 6.0, 9.0, 10.5):
        j = int(np.argmin(np.abs(tA - tt)))
        L.append("tau = %.2f s: stable area in [0, 4]^2 = %.3f (boundary)"
                 ", %.3f (charts); best decay rate %.4f s^-1"
                 % (tA[j], st["area_poly"][j], st["area_grid"][j],
                    -best[j, 2]))
    for k, g in enumerate(st["p_only_g"]):
        L.append("speed-only law (D = 0), g = %g: smallest growth rate %s "
                 "s^-1 at tau = %s s" % (
                     g, fmt(st["p_only"][k][[0, 4, 11, 23, 39]], "%.4f"),
                     fmt(tA[[0, 4, 11, 23, 39]], "%.2f")))
    L.append("root solvers on %d random gains: max |semi-discretization -"
             " spectral| = %.1e s^-1, max |direct - spectral| = %.1e "
             "s^-1, max |chi(root)| = %.1e" % (
                 len(sv), np.abs(sv[:, 4] - sv[:, 3]).max(),
                 np.abs(sv[:, 5] - sv[:, 3]).max(), sv[:, 6].max()))
    L.append("spectral convergence, N = %s: errors %s" % (
        fmt(st["conv_N"], "%d"), fmt(st["conv_err"])))
    L.append("")
    kr = hv["kick_rates"]
    d_kr = np.abs(kr[:, 4] - kr[:, 3])
    L += ["Delayed control in the full diver model (Fig. 10)",
          "-------------------------------------------------",
          "0.1 mm kicks, %d gain pairs at tau = 1, 3, 6, 9 s: |full - "
          "linear| growth rate median %.4f, max %.4f s^-1; sign agrees "
          "for %d of %d" % (len(kr), np.median(d_kr), d_kr.max(),
                            np.sum(np.sign(kr[:, 3]) == np.sign(kr[:, 4])),
                            len(kr)),
          "porpoising at tau = 3 s, D = %.3f: P = %s" % (
              hv["hopf_D"], fmt(hv["hopf_P"], "%.2f")),
          "   amplitude, full model: %s m" % fmt(hv["amp_sim"], "%.2f"),
          "   amplitude, harmonic balance: %s m"
          % fmt(hv["amp_hb"], "%.2f"),
          "   period, full model: %s s" % fmt(hv["per_sim"], "%.1f"),
          "   period, harmonic balance: %s s" % fmt(hv["per_hb"], "%.1f")]
    ok = np.isfinite(hv["per_hb"]) & np.isfinite(hv["per_sim"]) & \
        (hv["amp_hb"] > 0.05)
    L.append("   amplitude error where both > 0.05 m: max %.3f m; period "
             "error max %.1f s" % (
                 np.abs(hv["amp_sim"] - hv["amp_hb"])[ok].max(),
                 np.abs(hv["per_sim"] - hv["per_hb"])[ok].max()))
    for name in ("pd_best", "pd_hopf", "threshold"):
        z = hv["trace_z_" + name]
        L.append("0.5 m kick, %s: outcome %s at %.0f s, depth range "
                 "%.1f to %.1f m" % (
                     name, OUTCOMES[int(hv["trace_code_" + name])],
                     float(hv["trace_texit_" + name]), np.nanmin(z),
                     np.nanmax(z)))
    k = hv["kicks"]
    for name in ("pd", "threshold"):
        okk = hv["kick_ok_" + name]
        rec = k[okk]
        L.append("kicks %s m, %s law: back to rest for %s" % (
            fmt(k, "%.2f"), name,
            "kicks %.2f to %.2f m" % (rec.min(), rec.max()) if rec.size
            else "no kick"))
    for s in (2, 5):
        Pg = pm["P_%d" % s][:, :, list(GOOD)].sum(-1)
        Ps_ = pm["strict_%d" % s]
        i, j = np.unravel_index(np.argmax(Ps_), Ps_.shape)
        L.append("downcurrent, %s with PD law over P, D in [0, 4]: "
                 "P_escape %.3f to %.3f; P_strict %.3f to %.3f (best at "
                 "P = %.1f, D = %.1f); threshold rule P_escape %.3f, "
                 "P_strict %.3f" % (
                     STRATEGIES[s][0], Pg.min(), Pg.max(), Ps_.min(),
                     Ps_.max(), pm["Ps"][j], pm["Ds"][i],
                     pm["P_thr_%d" % s][list(GOOD)].sum(),
                     pm["strict_thr_%d" % s]))
        rap = pm["P_%d" % s][:, :, 5]
        L.append("   rapid ascent with PD law: %.3f to %.3f; threshold "
                 "rule %.3f" % (rap.min(), rap.max(),
                                pm["P_thr_%d" % s][5]))
    L.append("")

    # ------------------------------------------------- transient chaos
    ch = load_cache("chaos")
    wc = load_cache("water_chaos")
    L += ["Transient-chaos metrics (Fig. 11)",
          "---------------------------------",
          "water in the wall cell: kappa = %.5f s^-1, lambda (saddle) = "
          "%.5f s^-1, kappa/lambda = %.2f; trapped after 40 periods %.1f%%"
          % (wc["kappa"], wc["lam_saddle"],
             wc["kappa"] / wc["lam_saddle"], 100 * wc["trapped"])]
    i0 = int(np.argmin(np.abs(rb["dts"] - 0.1)))
    for s in ch["strategies"]:
        s = int(s)
        lam = ch["lam_%d" % s]
        lay = ch["layer_%d" % s]
        L.append("%s: FTLE quantiles 10/50/90%% = %s s^-1, positive for "
                 "%.0f%%; long-lived mean %.4f s^-1; kappa %s; alpha "
                 "(smooth) %.2f; kappa/lambda %s" % (
                     STRATEGIES[s][0],
                     fmt(np.nanpercentile(lam, [10, 50, 90]), "%.4f"),
                     100 * np.mean(lam[np.isfinite(lam)] > 0),
                     ch["lam_long_%d" % s],
                     "%.4f s^-1" % ch["kappa_%d" % s]
                     if np.isfinite(ch["kappa_%d" % s]) else "undefined",
                     rb["alpha_%d_%d_1" % (s, i0)],
                     "%.2f" % (ch["kappa_%d" % s] / ch["lam_long_%d" % s])
                     if np.isfinite(ch["kappa_%d" % s]) else "undefined"))
        L.append("   reversal layering, delta = %s m: changed outcomes %s;"
                 " reversal count differs %s (changed) vs %s (unchanged)"
                 % (fmt(ch["deltas"], "%g"), fmt(lay[:, 0], "%d"),
                    fmt(lay[:, 1], "%.2f"), fmt(lay[:, 2], "%.3f")))
    L.append("")

    # ------------------------------------------------- realistic sea
    from reef_downcurrent_escape import flow
    lad = load_cache("ladder")
    fc = load_cache("field")
    rr = load_cache("race_real")
    rcc = load_cache("race")
    inf = load_cache("info")
    ta = load_cache("turb_alpha")
    rcfg = cfg.realistic()
    xs = np.array([0.3, 0.5, 1.0, 2.0])
    zz = np.full(xs.size, 10.0)
    tz = np.zeros(xs.size)
    ratio = (flow.realistic_gradients(rcfg.with_(turb_I=0.0, pulse_bw=0.0),
                                      xs, zz, tz, None)["w"]
             / flow.gradients_2d(rcfg, xs, zz, tz)["w"])
    L += ["Realistic sea (Figs. 12, 13)",
          "----------------------------",
          "reef boundary layer: delta = %g m, z0 = %g m, displacement "
          "thickness %.2f m; downflow at %s m from the reef = %s of the "
          "idealized value" % (rcfg.bl_delta, rcfg.bl_z0,
                               flow.displacement_thickness(rcfg),
                               fmt(xs, "%g"), fmt(ratio, "%.2f")),
          "irregular pulsing: relative bandwidth %g, %d components; "
          "turbulence: %g%% of U0 per component, eddies %g to %g m, %d "
          "modes" % (rcfg.pulse_bw, rcfg.pulse_modes, 100 * rcfg.turb_I,
                     rcfg.turb_Lmax, rcfg.turb_Lmin, rcfg.turb_modes)]
    for s in STRATEGIES:
        L.append("%s: P_escape / strict by sea %s: %s" % (
            STRATEGIES[s][0], "/".join(str(r) for r in lad["rungs"]),
            "; ".join("%.3f / %.3f" % (
                lad["P_%s_%d" % (r, s)][list(GOOD)].sum(),
                lad["strict_%s_%d" % (r, s)]) for r in lad["rungs"])))
    esc_r = np.isin(rr["code"], GOOD)
    L.append("race rule from the idealized mean flow against S3 in the "
             "realistic sea: right for %.1f%% of %d divers"
             % (100 * ((rcc["Pi"] < 1) == esc_r).mean(), esc_r.size))
    for s in inf["strategies"]:
        s = int(s)
        L.append("%s: share of outcome uncertainty resolved by position at "
                 "turbulence %s%%: %s; alpha calm %.2f, turbulent (%g%%) "
                 "%.2f" % (
                     STRATEGIES[s][0], fmt(100 * inf["levels"], "%g"),
                     fmt([inf["R_%g_%d" % (I_, s)]
                          for I_ in inf["levels"]], "%.2f"),
                     ta["calm_alpha_%d" % s], 100 * float(ta["I"]),
                     ta["turb_alpha_%d" % s]))
    L.append("field card, realistic sea, reaction %s s:" % fmt(
        fc["reacts"], "%g"))
    for s in STRATEGIES:
        e = [fc["P_%d_%d" % (i, s)][list(GOOD)].sum()
             for i in range(len(fc["reacts"]))]
        sf = [fc["strict_%d_%d" % (i, s)] for i in range(len(fc["reacts"]))]
        i5 = 1
        P5 = fc["P_%d_%d" % (i5, s)]
        L.append("   %s: escape %s; safe %s; at 5 s too deep %.3f, rapid "
                 "%.3f; gas used median %.0f bar (90%% %.0f bar); exit "
                 "depth median %s m; deepest median %.1f m" % (
                     STRATEGIES[s][0], fmt(e, "%.3f"), fmt(sf, "%.3f"),
                     P5[4], P5[5], *fc["bar_used_%d_%d" % (i5, s)],
                     "%.1f" % fc["z_exit_%d_%d" % (i5, s)]
                     if np.isfinite(fc["z_exit_%d_%d" % (i5, s)])
                     else "-", fc["z_max_%d_%d" % (i5, s)]))
    L.append("")

    # -------------------------------------------------------- basins
    b = load_cache("basins")
    u = load_cache("uncertainty")
    L += ["Exit basins on the plane y = 0 (Fig. 4)",
          "---------------------------------------",
          "grid %d x %d, boxes of 5 x 5 cells; perturbations %s m"
          % (b["x"].size, b["z"].size, fmt(u["deltas"], "%g"))]
    for s in STRATEGIES:
        L.append("%s: S_b = %.3f, S_bb = %.3f, boundary boxes %.1f%%, "
                 "alpha = %.2f, f(delta) = %s"
                 % (STRATEGIES[s][0], b["Sb_%d" % s], b["Sbb_%d" % s],
                    100 * b["fb_%d" % s], u["alpha_%d" % s],
                    fmt(u["f_%d" % s], "%.4f")))
    L.append("")

    # --------------------------------------------------------- phase
    p = load_cache("phase")
    phis, Ss, code = p["phis"], p["Ss"], p["code"]
    good = np.isin(code, GOOD).mean(axis=-1)
    j0 = int(np.argmin(np.abs(Ss - cfg.S)))
    L += ["Swimmer and Boyle numbers, %d releases per cell (Fig. 6)"
          % code.shape[-1],
          "---------------------------------------------------------",
          "Phi = %s; S = %s L (Bo = %s)" % (fmt(phis, "%g"), fmt(Ss, "%g"),
                                            fmt(cfg.bo * Ss / cfg.S,
                                                "%.2f"))]
    for s in STRATEGIES:
        L.append("%s at S = %g L: P_escape = %s" % (
            STRATEGIES[s][0], Ss[j0], fmt(good[:, j0, s], "%.2f")))
    for s in (1, 3, 5):
        need = []
        for j in range(len(Ss)):
            ok = np.where(good[:, j, s] >= 0.9)[0]
            need.append(phis[ok[0]] if ok.size else np.nan)
        L.append("smallest Phi with P_escape >= 0.9 for %s, S = %s L: %s"
                 % (STRATEGIES[s][0], fmt(Ss, "%g"), fmt(need, "%g")))
    L.append("highest P_escape of S2 (compensator alone) anywhere: %.3f"
             % good[:, :, 2].max())
    gs = p["strict"].mean(axis=-1)
    L.append("strict escape: " + STRICT)
    for s in STRATEGIES:
        L.append("%s at S = %g L: P_strict = %s" % (
            STRATEGIES[s][0], Ss[j0], fmt(gs[:, j0, s], "%.2f")))
    i_b, j_b, s_b = np.unravel_index(np.argmax(gs), gs.shape)
    L.append("largest P_strict anywhere: %.3f (%s, Phi = %g, S = %g L)"
             % (gs.max(), STRATEGIES[s_b][0], phis[i_b], Ss[j_b]))
    L.append("")

    # --------------------------------------------------- verification
    v = load_cache("verification")
    Pd = v["P_dt"]
    g = Pd[:, :, list(GOOD)].sum(-1)
    L += ["Verification (Fig. 7)", "---------------------",
          "integrator, passive, dt = %s s: errors %s m; orders %s"
          % (fmt(v["dts"], "%g"), fmt(v["err_0"]),
             fmt(orders(v["err_0"]), "%.2f")),
          "integrator, finning, dt = %s s: errors %s m; orders %s "
          "(%d and %d of 200 divers stay clear of wall and surface)"
          % (fmt(v["dts"], "%g"), fmt(v["err_3"]),
             fmt(orders(v["err_3"]), "%.2f"), v["n_smooth_0"],
             v["n_smooth_3"]),
          "area preservation of the period map, dt = %s s: max |det J - 1| "
          "= %s" % (fmt(v["dts_area"], "%g"), fmt(v["det_err"])),
          "Melnikov closed form vs quadrature: max difference %.1e"
          % np.abs(v["mel_exact"] - v["mel_quad"]).max(),
          "velocity divergence (finite differences): max %.1e s^-1"
          % v["div_max"],
          "P_escape for dt = %s s: %s" % (
              fmt(v["dts_p"], "%g"),
              "; ".join("%s %s" % (STRATEGIES[s][0], fmt(g[:, s], "%.3f"))
                        for s in STRATEGIES)),
          "largest change of any outcome probability between dt = 0.1 "
          "and 0.05 s: %.3f" % np.abs(Pd[1] - Pd[2]).max(),
          "P_strict for dt = %s s: %s" % (
              fmt(v["dts_p"], "%g"),
              "; ".join("%s %s" % (STRATEGIES[s][0],
                                   fmt(v["Pstrict_dt"][:, s], "%.3f"))
                        for s in STRATEGIES)),
          "largest change of P_strict between dt = 0.1 and 0.05 s: %.3f"
          % np.abs(v["Pstrict_dt"][1] - v["Pstrict_dt"][2]).max()]
    write_report("results", L)
    print("\n".join(L))


if __name__ == "__main__":
    main()
