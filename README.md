# Supplementary Materials: A Race and a Fractal: Escaping Reef-Wall Downcurrents

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MIT License](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)
[![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)](https://matplotlib.org/)
![Version](https://img.shields.io/badge/version-0.0.1-blue)
![CSV and NPZ output](https://img.shields.io/badge/output-CSV%20%2B%20NPZ-informational)
![pycodestyle](https://img.shields.io/badge/code%20style-pycodestyle-informational)
![numpydoc docstrings](https://img.shields.io/badge/docstrings-numpydoc-informational)
![Tests](https://img.shields.io/badge/tests-pytest-informational)
![Fully reproducible](https://img.shields.io/badge/results-fully%20reproducible-brightgreen)
![No external data](https://img.shields.io/badge/data-none%20required-lightgrey)

Code, data and animations accompanying the manuscript

> **A Race and a Fractal: Escaping Reef-Wall Downcurrents**
>
> Sandy H. S. Herho, Mukti D. Wilopo, Iwan P. Anwar, Rusmawan Suwarman, Deny J. Puradimaja, Dasapta E. Irawan

Downcurrents on steep coral-reef walls, common at dive sites of the Indonesian archipelago, can carry a diver tens of meters down within a minute. We model the water as two pulsed, counter-rotating cells against a vertical wall, and the diver as an inertial body with quadratic drag, Boyle's-law gas, bounded fin thrust, a buoyancy compensator under delayed control and a finite gas supply. The idealized model is then exposed to a realistic sea, with a rough reef boundary layer, irregular pulsing and turbulence, and its results are turned into a field card in bar, meters and kilograms. Six results follow, each checked against theory or against changes in the numerics.

1. **The water.** The pulsed cells trade water through lobes whose area Melnikov theory gives in closed form, $`2\epsilon\,\mathrm{sech}(\hat\Omega/2)D^2`$. The computed lobes agree to within the expected second-order error.
2. **The trap.** Boyle feedback decides how the current kills. Without compressible gas a passive diver is swept into the upcurrent and every one rises too fast; with 12 L of gas, 99.7% sink past 40 m.
3. **The sideways exit is a race.** A diver swimming along the wall escapes if a one-dimensional race number, the time to leave sideways over the time to sink past the limit, is below one. This rule reproduces the full model for 96.1% of 24 000 divers across 48 swimmer and gas settings. The key physics is that quadratic drag couples swimming and sinking, so swimming hard slows the Boyle descent; leaving that coupling out drops the agreement to 82.2%.
4. **The vertical exit is layered.** Strategies that react to vertical speed (finning up, the compensator alone) have rough outcome boundaries: uncertainty exponents of 0.55 to 0.69 with smooth control rules, against 0.79 to 1.16 for the sideways strategies, at every control delay from 0.1 to 8 s. The roughness is not that of a chaotic saddle: half of the divers have negative finite-time Lyapunov exponents, and the Kantz-Grassberger estimate $`\kappa/\lambda`$ misses the measured exponents by factors of 2 to 45. Instead, for the strategies with vertical feedback, 70% to 100% of release pairs with different outcomes differ in how many times the diver reversed vertically, against 1% to 12% of pairs with the same outcome. Each up-down cycle of the delayed feedback adds a layer to the basins, so the boundaries are fractal-like over the 2.5 decades measured rather than fractal in the asymptotic sense.
5. **Responding to speed alone cannot hold depth.** Linearized at the neutral depth, a compensator that responds to vertical speed is delayed proportional control of depth against the Boyle instability, the delayed inverted pendulum. It never stabilizes an undamped diver. Adding the rate of change of speed (a PD law on depth) stabilizes hovering for delays up to $`\tau_c = \sqrt{2}/\omega_B = 11.0`$ s, beyond which no gains work. The full nonlinear model reproduces the linear growth rates to within 0.005 s⁻¹, and the porpoising beyond the Hopf boundary to within 0.011 m of a harmonic-balance prediction. Holding depth is not escaping, though: the PD law alone still fails in the downcurrent, and it helps only together with the sideways swim, raising the strict-escape probability from 0.12 to as much as 0.29, with similar values just inside and just outside the linear stable region.
6. **A realistic sea keeps the picture and sharpens the advice.** A log-law boundary layer on the reef (5 cm roughness, 3 m thick), pulsing with 20% bandwidth and 15% turbulence with eddies from 10 m to 0.5 m leave the ranking of the strategies unchanged, and the race number computed from the idealized mean flow still predicts the sideways exit for 93.7% of divers. Turbulence splits the two exits further: in the same sea state, the boundaries of the vertical strategies become almost space-filling (uncertainty exponents 0.05 to 0.08), and the release position resolves 54% of the outcome uncertainty of finning up against 82% for the sideways swim. Within 0.3 m of the reef the downflow is half of its open-water value. Each second of hesitation before finning up costs 3 to 4 percentage points of safe arrival.

The sideways exit is therefore predictable and the vertical one is not. A strict safety grade (exit no deeper than 18 m, slow ascent, gas reserve) exposes a tension between the two: the sideways exit gets divers out but deep, while finning up arrives shallow but often too fast. No idealized strategy does both reliably.

![Six strategies](outputs/animations/anim02_strategies.gif)

*Six ways out.* The same 240 divers, drawn at random from the 20 000-diver ensemble behind the statistics, under each strategy; color shows how each one ends. Under each panel the top bar gives the outcome shares of the whole ensemble, with the escape probability, its 95% Wilson interval and the strict-escape probability below it, and the bottom bar fills with the outcomes of the divers shown as they are reached. The 240 shown divers are an illustration: 240 keeps the dots and trails readable in six small panels, and their escape fractions differ from the ensemble values by sampling error alone (about ±6 percentage points at 95% for a probability near 0.5).

## Contents

1. [The model](#the-model)
2. [Notation](#notation)
3. [The six strategies](#the-six-strategies)
4. [Main results](#main-results)
5. [Field card for divers](#field-card-for-divers)
6. [How to use, step by step](#how-to-use-step-by-step)
7. [Repository layout](#repository-layout)
8. [Figures and animations](#figures-and-animations)
9. [Limitations](#limitations)
10. [Citation, authors, acknowledgments, license](#citation)

## The model

All symbols are defined in the [Notation](#notation) table. Derivations and the numerical method are given in full in `docs/model.md`.

### The water

With $`X = x/D`$ and $`Z = z/D`$ ($`z`$ positive downward), the flow in the vertical plane through the downcurrent derives from the streamfunction

```math
\psi = \frac{U_0 D}{\pi}\,\sin\!\big(\pi f(X, t)\big)\,h(Z), \qquad f = a X^2 + (1 - 2a)X, \qquad a(t) = \epsilon \sin\omega t,
```

with $`u = -\partial\psi/\partial z`$ and $`w = \partial\psi/\partial x`$, so the flow is divergence-free. In the cells $`h = \sin\pi Z`$; below them $`h = -\pi s(1 + s/\delta)e^{-s/\delta}`$, $`s = Z - 1`$, which matches $`h`$ and its first two derivatives at the cell bottom and lets the circulation die out. The wall, the surface and the cell bottom are streamlines. The pulsation moves the boundary between the wall cell and the offshore cell back and forth. Along the wall the velocity decays as $`\mathrm{sech}^2(y/L_y)`$, with no along-wall component, so the downcurrent has a finite span and the field stays divergence-free.

### Lobes and the Melnikov function

Without pulsation the cell boundary $`X = 1`$ is a heteroclinic orbit between hyperbolic points at the cell bottom and at the surface. To first order in $`\epsilon`$ the distance between the broken manifolds is set by the Melnikov function

```math
M(s_0) = -\epsilon\,\hat\Omega\,\mathrm{sech}\!\left(\frac{\hat\Omega}{2}\right)\cos(\hat\Omega s_0), \qquad \hat\Omega = \frac{\omega D}{U_0},
```

whose simple zeros prove that the cells exchange water through lobes for every small $`\epsilon > 0`$. Each lobe has the area

```math
\mu = 2\epsilon\,\mathrm{sech}\!\left(\frac{\hat\Omega}{2}\right)D^2 ,
```

and the exchange rate $`\mu/T`$ is largest at $`\hat\Omega^* = 2.40`$, the root of $`(\hat\Omega/2)\tanh(\hat\Omega/2) = 1`$.

### The diver

The velocity $`\mathbf v`$ of the diver obeys

```math
(m + C_m\rho V)\frac{d\mathbf v}{dt} = (1 + C_m)\rho V\frac{D\mathbf u}{Dt} + \tfrac12\rho\,C_dA\,|\mathbf u - \mathbf v|(\mathbf u - \mathbf v) + B(z, \Delta S)\,\mathbf e_z + T\,\mathbf e_s ,
```

where the first term is the pressure-gradient and added-mass force of the accelerating water, the second quadratic drag, the third the net sinking force and the last the fin thrust. With $`S`$ surface liters of compressible gas (wetsuit and compensator), neutral at the trim depth $`z_n`$,

```math
B(z, \Delta S) = \rho g\left[\frac{S}{1 + z_n/H} - \frac{S + \Delta S}{1 + z/H}\right], \qquad \frac{\partial B}{\partial z} = \frac{\rho g S}{H(1 + z/H)^2} > 0 ,
```

so the deeper the diver, the heavier: neutral buoyancy is unstable. A small displacement from $`z_n`$ grows with the rate $`\lambda_B = [\rho g S/(m_{\rm eff} H (1 + z_n/H)^2)]^{1/2}`$. The compensator gas $`\Delta S`$ and the cylinder gas $`G`$ follow

```math
\frac{d\Delta S}{dt} = q_{\rm in}\chi_{\rm in} - q_{\rm vent}\left(1 + \frac{z}{H}\right)\chi_{\rm vent}, \qquad \frac{dG}{dt} = -\mathrm{SAC}\left(1 + \frac{z}{H}\right)(1 + k\chi_{\rm fin}) - q_{\rm in}\chi_{\rm in},
```

and the over-pressure valve caps the compensator volume.

### Two dimensionless numbers

```math
\Phi = \frac{V_{\rm swim}}{U_0}, \qquad \mathrm{Bo} = \frac{\rho g S}{\tfrac12\rho\,C_dA\,U_0^2} .
```

$`\Phi`$ compares the diver's best fin speed with the current; $`\mathrm{Bo}`$ compares the largest possible change in buoyancy with the drag of the current.

### Outcomes

Each run ends at the first of: **out of gas**; **too deep** ($`z > z_{\max}`$); **rapid ascent** (faster than $`w_{\rm rapid}`$ without a pause over more than $`\Delta z_{\rm rapid}`$); **escaped upward** ($`z < z_{\rm safe}`$); **escaped along the wall** ($`|y| > y_{\rm out}`$); **escaped offshore** ($`x > 2D`$); or **unresolved** after $`t_{\max}`$.

An escape only means the diver left the downcurrent without first meeting a harmful outcome; the run stops there, and the ascent that follows is not modeled. Escapes are therefore also graded by a **strict** test: the diver leaves no deeper than $`z_{\rm strict} = 18`$ m, never rises faster than $`w_{\rm strict} = 10`$ m/min without a pause over more than $`\Delta z_{\rm strict} = 3`$ m, and keeps at least $`G_{\rm strict} = 500`$ L of gas. The strict limits do not end a run; they only grade escapes.

### The race number

For a diver swimming along the wall, a reduced model keeps only the downward water velocity at the diver, Boyle's law and the drag coupling of swimming and sinking. A steady drag balance $`\tfrac12\rho C_dA|\mathbf r|\mathbf r = (T, B)`$ splits the slip velocity $`\mathbf r`$ in the proportions of thrust and sinking force:

```math
v_y = \frac{T}{F}|\mathbf r|, \qquad w_r = \frac{B}{F}|\mathbf r|, \qquad |\mathbf r| = \sqrt{\frac{F}{\tfrac12\rho C_dA}}, \qquad F = \sqrt{T^2 + B^2} .
```

Integrating $`dy/dt = \pm v_y`$ and $`dz/dt = g(y)\,w + w_r`$ gives the time $`t_{\rm side}`$ to leave sideways and the time $`t_{\rm deep}`$ to pass the depth limit, and the race number

```math
\Pi = \frac{t_{\rm side}}{t_{\rm deep}} ,
```

with escape predicted for $`\Pi < 1`$.

### Delayed depth control

With $`\zeta = z - z_n`$ and $`\sigma`$ the gas added to the compensator, the net sinking force expands to first order as $`m_{\rm eff}\zeta'' = \kappa\zeta - c\zeta' - \beta\sigma`$, with the Boyle stiffness $`\kappa = dB/dz`$ and $`\beta = \rho g/(1 + z_n/H)`$ per surface liter. Quadratic drag has no first-order part at rest, so $`c = 0`$ for a hovering diver. A compensator law in rate form, $`\sigma' = K_p\zeta'(t-\tau) + K_d\zeta''(t-\tau)`$, integrates to $`\sigma = K_p\zeta(t-\tau) + K_d\zeta'(t-\tau)`$. In units of the Boyle rate $`\omega_B = (\kappa/m_{\rm eff})^{1/2}`$ this is the delayed PD-controlled inverted pendulum

```math
\zeta'' + 2g\zeta' - \zeta + P\zeta(t-\theta) + D\zeta'(t-\theta) = 0,\qquad
\chi(s) = s^2 + 2gs - 1 + (P + Ds)e^{-s\theta},
```

with $`\theta = \omega_B\tau`$, $`P = \beta K_p/\kappa`$, $`D = \beta K_d\omega_B/\kappa`$ and $`g = c/(2m_{\rm eff}\omega_B)`$. The threshold rule of `S2` responds to speed only, so its linear part is the case $`D = 0`$. Roots cross the imaginary axis on $`P = 1`$ and on the curve $`P = (1+W^2)\cos W\theta + 2gW\sin W\theta`$, $`D = [(1+W^2)\sin W\theta - 2gW\cos W\theta]/W`$ (D-subdivision). For $`g = 0`$ the stable region vanishes at $`\theta_c = \sqrt{2}`$. Rightmost roots are computed by Chebyshev collocation of the infinitesimal generator and Newton refinement, and checked by first-order semi-discretization and by direct integration. Porpoising beyond the Hopf boundary is predicted by harmonic balance: quadratic drag on $`\zeta = A\sin\omega t`$ acts as linear damping $`c = (4/3\pi)\rho C_dA\,A\omega`$, and the limit cycle sits where this damping puts the root pair on the imaginary axis. The full diver model can run the same law (`bcd_law="pd"`), with the inflator and dump-valve rates as limits.

### The realistic sea

Three optional layers make the water seen by the divers more realistic. Each keeps the flow exactly divergence-free, each diver gets its own random realization, and two ensembles of the same size see the same realizations, so that nearby releases can be compared in the same sea state.

* **Reef boundary layer.** The streamfunction is multiplied by $`b(x) = \Phi(x)/x`$, where $`\Phi' = \phi`$ is the log-law profile $`\phi = \min\{1,\ \ln(1 + x/z_0)/\ln(1 + \delta_{bl}/z_0)\}`$. Next to the reef the downflow $`w = \partial_x(b\psi)`$ then follows the log law exactly; beyond $`\delta_{bl}`$ the cells are only weakened by the displacement thickness, $`b = 1 - \Delta/x`$ with $`\Delta = 0.68`$ m. The baseline uses a roughness length $`z_0 = 5`$ cm and $`\delta_{bl} = 3`$ m, values of the order expected for a coral reef face.
* **Irregular pulsing.** The sinusoid $`\epsilon\sin\omega t`$ becomes a narrow-band random signal of the same rms, $`\epsilon J^{-1/2}\sum_j\sin(\omega_j t + \varphi_j)`$ with $`\omega_j = \omega(1 + 0.2\,\xi_j)`$ and $`J = 8`$, softly limited below 0.45 so that the cells stay ordered.
* **Turbulence.** A random sum of 32 Fourier modes of the streamfunction, $`\psi' = m(x)\sum_n A_n\sin(\mathbf k_n\cdot\mathbf x + \omega_n t + \varphi_n)`$, with eddies from 10 m down to 0.5 m (about the size of a diver), a Kolmogorov $`k^{-5/3}`$ spectrum, an rms velocity of 15% of the peak current per component and eddy-turnover frequencies. The wall factor $`m = (1 - e^{-x/\ell})^2`$ with $`\ell = 1`$ m brings it to rest at the reef.

All derivatives are in closed form, so the added-mass force uses the exact material acceleration of the turbulent water.

### Numerical method in brief

Classical fourth-order Runge-Kutta for water parcels ($`\Delta t = 0.5`$ s) and divers ($`\Delta t = 0.1`$ s), with all flow derivatives in closed form. Fin and compensator commands are held over each step and read the vertical velocity of $`t_{\rm delay}`$ earlier from a ring buffer. The wall is impermeable. Stable and unstable manifolds are computed by integrating log-spaced seeds near the boundary hyperbolic trajectories, with adaptive insertion of points; primary lobes are bounded by consecutive primary intersection points. Basin entropy and the uncertainty exponent measure how sensitive the outcome is to the release point.

## Notation

| Symbol | Meaning | Value or unit |
|---|---|---|
| $`x, y, z`$ | offshore distance from the wall, distance along the wall, depth (down) | m |
| $`t`$ | time | s |
| $`D`$ | depth and width of each cell | $`30\ \mathrm{m}`$ |
| $`X, Z`$ | $`x/D`$, $`z/D`$ | |
| $`U_0`$ | peak speed of the steady cells | $`1\ \mathrm{m\,s^{-1}}`$ |
| $`\epsilon`$ | pulsation amplitude (shift of the cell boundary in units of $`D`$) | $`0.25`$ |
| $`T`$, $`\omega`$ | pulsation period, angular frequency $`2\pi/T`$ | $`80\ \mathrm{s}`$ |
| $`\hat\Omega`$ | $`\omega D/U_0`$ | $`2.36`$ |
| $`\delta`$ | decay depth below the cells, in units of $`D`$ | $`0.2`$ |
| $`L_y`$ | along-wall half-width of the downcurrent | $`25\ \mathrm{m}`$ |
| $`\psi`$ | streamfunction | $`\mathrm{m^2\,s^{-1}}`$ |
| $`\mathbf u = (u, v, w)`$ | water velocity ($`v = 0`$) | $`\mathrm{m\,s^{-1}}`$ |
| $`M`$, $`\mu`$ | Melnikov function; lobe area | ; $`\mathrm{m^2}`$ |
| $`\rho`$, $`g`$ | sea-water density; gravity | $`1025\ \mathrm{kg\,m^{-3}}`$; $`9.81\ \mathrm{m\,s^{-2}}`$ |
| $`H`$ | depth of one atmosphere of sea water | $`10.08\ \mathrm{m}`$ |
| $`m`$, $`V`$ | mass of diver and equipment; displaced volume | $`100\ \mathrm{kg}`$; $`m/\rho`$ |
| $`C_m`$, $`m_{\rm eff}`$ | added-mass coefficient; $`m + C_m\rho V`$ | $`0.5`$; $`150\ \mathrm{kg}`$ |
| $`C_dA`$ | drag area | $`0.2\ \mathrm{m^2}`$ |
| $`S`$ | compressible gas (wetsuit and compensator), surface liters | $`12\ \mathrm{L}`$ |
| $`S_{\rm bcd,0}`$ | part of $`S`$ in the compensator | $`5\ \mathrm{L}`$ |
| $`z_n`$ | depth of neutral trim | $`12\ \mathrm{m}`$ |
| $`B`$ | net sinking force | N |
| $`\Delta S`$ | gas added to the compensator, surface liters | L |
| $`V_{\rm bcd,max}`$ | compensator volume at which its over-pressure valve opens | $`15\ \mathrm{L}`$ |
| $`V_{\rm swim}`$, $`T`$ (thrust) | best still-water fin speed; fin thrust $`\tfrac12\rho C_dA V_{\rm swim}^2`$ | $`0.8\ \mathrm{m\,s^{-1}}`$; $`65.6\ \mathrm{N}`$ |
| $`\mathbf e_z`$, $`\mathbf e_s`$ | downward unit vector; swimming direction | |
| $`q_{\rm in}`$, $`q_{\rm vent}`$ | inflator flow (surface L/s); dump flow (ambient L/s) | $`1`$; $`3\ \mathrm{L\,s^{-1}}`$ |
| $`w_{\rm inflate}`$, $`w_{\rm vent}`$ | control thresholds on sinking and rising speed | $`0.1`$; $`0.15\ \mathrm{m\,s^{-1}}`$ |
| $`t_{\rm react}`$, $`t_{\rm delay}`$ | time to start a strategy; delay of buoyancy control | $`5\ \mathrm{s}`$; $`3\ \mathrm{s}`$ |
| $`G`$ | gas in the cylinder, surface liters | $`1200\ \mathrm{L}`$ at the start |
| $`\mathrm{SAC}`$, $`k`$ | surface consumption at rest; extra at full effort | $`20\ \mathrm{L\,min^{-1}}`$; $`3`$ |
| $`z_{\rm safe}`$, $`z_{\max}`$ | safety-stop band; depth limit | $`5\ \mathrm{m}`$; $`40\ \mathrm{m}`$ |
| $`w_{\rm rapid}`$, $`\Delta z_{\rm rapid}`$ | rapid-ascent speed and depth range | $`0.3\ \mathrm{m\,s^{-1}}`$; $`6\ \mathrm{m}`$ |
| $`y_{\rm out}`$ | along-wall exit distance | $`50\ \mathrm{m}`$ |
| $`z_{\rm strict}`$, $`w_{\rm strict}`$, $`\Delta z_{\rm strict}`$, $`G_{\rm strict}`$ | strict escape: deepest exit, ascent speed and range, gas reserve | $`18\ \mathrm{m}`$; $`10\ \mathrm{m\,min^{-1}}`$; $`3\ \mathrm{m}`$; $`500\ \mathrm{L}`$ |
| $`t_{\max}`$, $`\Delta t`$ | run length; diver time step | $`600\ \mathrm{s}`$; $`0.1\ \mathrm{s}`$ |
| $`\Phi`$, $`\mathrm{Bo}`$ | swimmer number; Boyle number | $`0.80`$; $`1.18`$ |
| $`\lambda_B`$ | growth rate of the Boyle instability | $`(7.8\ \mathrm{s})^{-1}`$ at $`z_n`$ |
| $`\sigma`$ | finite-time Lyapunov exponent | $`\mathrm{s^{-1}}`$ |
| $`S_b`$, $`S_{bb}`$ | basin entropy; boundary basin entropy | nats |
| $`\alpha`$ | uncertainty exponent of a basin boundary | |
| $`t_{\rm side}`$, $`t_{\rm deep}`$ | reduced-model times to leave sideways and to pass the depth limit | s |
| $`\Pi`$ | race number $`t_{\rm side}/t_{\rm deep}`$ | |
| $`F`$, $`\mathbf r`$, $`v_y`$, $`w_r`$ | combined thrust and sinking force; slip velocity; its along-wall and vertical parts | N; $`\mathrm{m\,s^{-1}}`$ |
| $`w_{\rm smooth}`$ | width of the smooth (logistic) control rules in the robustness test | $`0.02\ \mathrm{m\,s^{-1}}`$ |

## The six strategies

| Code | Strategy | Fins | Compensator |
|---|---|---|---|
| `S0` | passive | none | none |
| `S1` | swim up | full effort up, paused while rising faster than $`w_{\rm vent}`$ | none |
| `S2` | compensator | none | inflate when sinking, vent when rising (delayed) |
| `S3` | swim along wall | full effort along the wall, away from the center | none |
| `S4` | swim offshore | full effort away from the wall | none |
| `S5` | along wall + compensator | as `S3` | as `S2` |

Each strategy starts 5 s after the release. The ensembles release 20 000 divers on the wall face ($`1 \le x \le 6`$ m, $`6 \le z \le 14`$ m, $`|y| \le 12.5`$ m) at a random pulsation phase, moving with the water. All strategies use the same releases.

## Main results

All numbers come from `outputs/reports/results.txt`. They are outputs of an idealized model and are not dive guidance. The baseline diver has swimmer number $`\Phi = 0.8`$ and Boyle number $`\mathrm{Bo} = 1.18`$.

**1. The cells trade water through lobes, as Melnikov theory predicts (Figs. 1d, 2, 7b).** At $`\epsilon = 0.25`$ the lobe bounded by the computed manifolds has an area of $`242.5\ \mathrm{m^2}`$, against $`253.1\ \mathrm{m^2}`$ from the Melnikov formula, about 28% of the wall cell per period. Their relative difference falls as $`\epsilon^{1.96}`$, from $`4.2\times10^{-2}`$ at $`\epsilon = 0.25`$ to $`2.2\times10^{-5}`$ at $`\epsilon = 0.005`$, as expected for a first-order theory. The baseline pulsation ($`\hat\Omega = 2.36`$) lies close to the frequency of fastest exchange ($`\hat\Omega^* = 2.40`$). Of the water in the wall cell, 72.6% is still there after one period, 12.4% after ten and 4.7% after thirty; 3.1% never leaves in sixty periods.

**2. Boyle feedback chooses the trap (Figs. 1b, 1c, 3c, 3d).** The net sinking force of the baseline diver grows from zero at 12 m to 14.6 N at 20 m and 30.8 N at 40 m, and a small departure from the trim depth grows with an e-folding time of 7.8 s. The same 20 000 releases with and without compressible gas give:

| Strategy | escape with 12 L gas | escape with no gas | main harm with gas | main harm without gas |
|---|---|---|---|---|
| `S0` passive | 0.003 | 0.000 | too deep 0.997 | rapid ascent 1.000 |
| `S1` swim up | 0.559 | 0.540 | rapid ascent 0.425 | out of gas 0.344 |
| `S2` compensator | 0.030 | 0.000 | too deep 0.654 | rapid ascent 0.928 |
| `S3` along wall | 0.625 | 1.000 | too deep 0.375 | none |
| `S4` offshore | 0.121 | 0.000 | rapid ascent 0.768 | rapid ascent 1.000 |
| `S5` along wall + compensator | 1.000 | 0.999 | none | none |

Without Boyle feedback the downcurrent is a conveyor belt: water that sinks along the wall rises again offshore, and a neutral diver rides it up too fast. With Boyle feedback the descent feeds on itself and the same divers sink past the limit. Full fin thrust (65.6 N) is below the drag of the peak current (102.5 N), so neither trap can be out-swum head-on. Boyle feedback is also what makes swimming along the wall fail: it escapes 100% without compressible gas and 62.5% with it. The compensator added to it restores the 100%.

**3. The sideways exit is a deterministic race (Fig. 5a, 5b).** For a diver swimming along the wall, the reduced model of `docs/model.md` (Section 3.8) gives a race number $`\Pi = t_{\rm side}/t_{\rm deep}`$ from two one-dimensional equations: the time to cover the along-wall distance and the time to sink past 40 m. Over all 24 000 releases of the swimmer and gas sweep, the rule "escape if $`\Pi < 1`$" matches the full model for 96.1% of divers. The escape probability falls from 0.91 for $`0.8 < \Pi \le 0.9`$ to 0.18 for $`0.95 < \Pi \le 1`$ and 0.07 just above one; it crosses one half at $`\Pi = 0.93`$. Per setting of $`\Phi`$ and $`S`$, the predicted escape probability differs from the full model by 0.029 on average and 0.154 at most.

The race works only because quadratic drag couples swimming and sinking. The drag on the diver depends on the total slip speed, so a diver finning sideways at thrust $`T`$ sinks with slip $`B/(\tfrac12\rho C_dA V_{\rm swim})`$ instead of $`(2B/\rho C_dA)^{1/2}`$: swimming hard slows the Boyle descent. A race that ignores the coupling matches only 82.2% of divers, with errors up to 0.63 per setting, and places the threshold near $`\Pi = 1.3`$ instead of one.

**4. Vertical feedback makes the outcome boundaries rough (Figs. 4, 5c, 5d).** Strategies that respond to the diver's vertical speed with a 3 s delay have fractal outcome boundaries in the release plane:

| Strategy | $`\alpha`$, on/off rules ($`\Delta t = 0.1, 0.05, 0.025`$ s) | $`\alpha`$, smooth rules |
|---|---|---|
| `S1` swim up | 0.42, 0.52, 0.60 | 0.67, 0.69, 0.64 |
| `S2` compensator | 0.43, 0.54, 0.52 | 0.63, 0.55, 0.56 |
| `S3` along wall | 1.16, 1.16, 1.08 | (no control) |
| `S5` along wall + compensator | 0.82, 0.79, 0.79 | 0.82, 0.87, 0.86 |

A smooth boundary has $`\alpha = 1`$. With on/off rules part of the roughness comes from switching once per time step, and the exponents of `S1` rise toward the smooth-rule values as the step shrinks. With smooth logistic rules the exponents stay between 0.55 and 0.69 at every step, so the fractal boundaries do not come from the switching. Nor do they require a long delay (Fig. 8). At the production step, shifting the release point by 3 mm changes the outcome of about 1% of releases for `S1` and `S2`, and of none for `S3`. The basin maps of Fig. 4 show the same contrast: the basin entropy of `S1` and `S2` (0.066 and 0.054) is about twice that of the sideways strategies (0.026 to 0.028).

**5. Leaving the current and arriving shallow pull apart (Figs. 3c, 6d to 6f).** Under the strict test, an escape counts only if it ends no deeper than 18 m, with no ascent faster than 10 m/min over more than 3 m and at least 42 bar left in a 12 L cylinder (500 surface liters).

| Strategy | strict escape [95% interval] | why escapes fail the strict test |
|---|---|---|
| `S0` passive | 0.003 [0.002, 0.004] | none fail |
| `S1` swim up | 0.279 [0.273, 0.286] | ascent rate 0.236, gas 0.043 |
| `S2` compensator | 0.001 [0.001, 0.002] | ascent rate 0.029 |
| `S3` along wall | 0.004 [0.003, 0.005] | exit deeper than 18 m 0.621 |
| `S4` offshore | 0.000 [0.000, 0.001] | exit deeper than 18 m 0.117 |
| `S5` along wall + compensator | 0.121 [0.117, 0.126] | exit deeper than 18 m 0.879 |

The fractions in the last column are of all releases. Swimming along the wall leaves the current at a median depth of 24.5 m with the compensator and 36.8 m without it. Finning up becomes the best strategy under the strict test for every swimmer number up to 1.2 at the baseline gas volume, peaking at 0.67 at $`\Phi = 1.2`$; stronger swimmers do worse again (0.15 at $`\Phi = 1.6`$) because they rise too fast. The highest strict probability anywhere in the sweep is 0.88, for finning up with $`\Phi = 1.2`$ and $`S = 4`$ L. The predictable exit thus delivers divers deep, and the exit that arrives shallow is the unpredictable one. Which matters more depends on the ascent after leaving the current, which the model does not follow.

**6. The swimmer number decides, the Boyle number shifts the threshold (Fig. 6).** The smallest $`\Phi`$ at which a strategy escapes in at least 90% of releases is 0.4 to 1.0 for `S5`, 0.6 to 1.2 for `S3` and 1.0 to 1.2 for `S1`, rising with the compressible gas from 4 to 24 L ($`\mathrm{Bo}`$ from 0.39 to 2.35). A diver with more neoprene and gas needs to swim harder. The compensator alone never escapes in more than 4.4% of releases anywhere in the sweep.

**7. Delay and reaction time set the odds, not the fractality (Fig. 8).** The baseline diver acts on a vertical speed that is 3 s old and starts any strategy 5 s after release. Both times were varied with 4000 releases per value; the uncertainty exponents use 1500 release points and smooth rules, and their standard errors from binomial resampling are 0.03 to 0.11.

| Control delay (s) | 0.1 | 1 | 2 | 3 | 5 | 8 |
|---|---|---|---|---|---|---|
| `S1` escape / strict | 0.74 / 0.58 | 0.72 / 0.51 | 0.63 / 0.41 | 0.57 / 0.29 | 0.43 / 0.12 | 0.27 / 0.05 |
| `S5` escape / strict | 1.00 / 0.45 | 1.00 / 0.26 | 1.00 / 0.15 | 1.00 / 0.12 | 1.00 / 0.12 | 0.99 / 0.03 |
| `S1` $`\alpha`$ | 0.75 | 0.53 | 0.68 | 0.62 | 0.88 | 0.49 |
| `S2` $`\alpha`$ | 0.89 | 0.70 | 0.33 | 0.60 | 0.69 | 0.78 |

A slower response hurts finning up most: its escape probability falls from 0.74 to 0.27 and its strict probability from 0.58 to 0.05 as the delay grows from 0.1 to 8 s, because a late correction lets the ascent run away. The compensator added to the sideways swim keeps the diver out of the current at every delay, but arrives shallow (strict escape) nearly four times more often with a 0.1 s response than with a 3 s one. The exponents scatter between 0.33 and 0.89 without a trend, with means of 0.66 (`S1`) and 0.67 (`S2`); none reaches the smooth value of one. Even a nearly instantaneous controller therefore leaves the vertical exit fractal.

| Reaction time (s) | 0 | 2.5 | 5 | 10 | 15 | 20 |
|---|---|---|---|---|---|---|
| `S1` swim up | 0.66 | 0.60 | 0.57 | 0.43 | 0.28 | 0.17 |
| `S3` along wall | 0.84 | 0.74 | 0.62 | 0.37 | 0.19 | 0.09 |
| `S5` along wall + compensator | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 |
| race rule right (`S3`, 500 divers) | 0.89 | 0.86 | 0.83 | 0.77 | 0.82 | 0.87 |

Each second of hesitation costs the sideways swim about 5 percentage points of escape over the first 10 s, since Boyle feedback has carried the diver deeper before the race starts. Swimming along the wall beats finning up for reactions shorter than about 7 s and loses to it after. Adding the compensator removes that dependence up to 15 s. The race rule stays right for 77% to 89% of the baseline divers at every reaction time. Its accuracy here is lower than the 96.1% of the full sweep because the baseline setting lies close to $`\Pi = 1`$, and the reduced model overestimates the share of escapes at every reaction time, by 0.09 without hesitation and by up to 0.18 at 10 s, when the diver starts the race already deep and moving down.

**8. Delayed depth control (Figs. 9, 10).** For the baseline diver at 12 m, $`\kappa = 2.49\ \mathrm{N\,m^{-1}}`$, $`\beta = 4.59`$ N per liter and $`\omega_B = 0.129\ \mathrm{s^{-1}}`$ ($`T_B = 7.75`$ s).

- *Speed alone fails.* With $`D = 0`$ and no damping, every gain leaves a growing mode at every delay, from 0.002 s⁻¹ at 0.25 s to 0.065 s⁻¹ at 10 s. Linear damping $`g = 0.3`$ rescues delays below about 4 s only.
- *Speed and its change succeed, up to a limit.* The stable region of the PD law shrinks from 11.0 (in units of the scaled gains, inside $`0 \le P, D \le 4`$) at 1 s to 7.8 at 3 s, 0.44 at 6 s and 0.014 at 9 s, and vanishes at $`\tau_c = 11.0`$ s. The D-subdivision boundary and the spectral charts give the same areas to within 0.15. At the 3 s baseline the fastest decay, 0.178 s⁻¹, comes with $`K_p = 0.77`$ L per meter and $`K_d = 5.96`$ L per m/s: a diver should add about 6 L for each 1 m/s that the sinking speed has grown, not for the speed itself.
- *The nonlinear model agrees.* For 0.1 mm kicks at 32 gain pairs and four delays, the full model's growth rates differ from the linear ones by 0.0006 s⁻¹ (median) and 0.005 s⁻¹ (largest), with the sign right every time. Beyond the Hopf boundary the diver porpoises with an amplitude that rises linearly from zero, as quadratic drag implies, and matches harmonic balance to 0.011 m in amplitude and 1.4 s in period.
- *The threshold rule creeps down.* After a 0.5 m kick in still water the threshold rule lets the diver sink at just under its 0.1 m/s trigger, inflates in bursts that cannot catch up with Boyle compression, and runs out of gas at 296 s and 179 m when depth limits are lifted. Under the usual limits it recovers from no kick at all. The best PD law returns to rest from 1.5 m above to 5.9 m below the neutral depth.
- *Holding depth is not escaping.* In the downcurrent, the PD law used alone escapes at most 1.9% of divers and up to 99.5% end in rapid ascents, because gas added during the plunge expands once the current lets go. Combined with the sideways swim (`S5`) it escapes 72% to 100% of divers for gains inside the linear stable region and as few as 34% for gains below $`P = 1`$. Its strict-escape probability rises from 0.12 (threshold rule) to at most 0.27 inside the stable region and 0.29 just outside it, at high depth gain. Stability of hovering is therefore a guide to good gains in the current, not a guarantee.

**9. Fractal-like, not chaotic (Fig. 11).** The water does have a chaotic saddle: parcels leave the wall cell at $`\kappa = 0.0021\ \mathrm{s^{-1}}`$ while their twins separate at $`\lambda = 0.0081\ \mathrm{s^{-1}}`$, so $`\kappa/\lambda = 0.26`$, and 3.1% stay trapped after 40 periods. The divers do not inherit it. Their finite-time Lyapunov exponents, from twins 1 µm apart with smooth control rules, have medians of −0.004 to 0.007 s⁻¹ and are positive for only 45% to 60% of divers. For a hyperbolic chaotic saddle in a plane the uncertainty exponent equals $`\kappa/\lambda`$ (Kantz-Grassberger), but here $`\kappa/\lambda`$ is 30, 1.2 and 2.5 for `S1`, `S2` and `S3`, against measured exponents of 0.67, 0.63 and 1.16, and the exits of `S5` bunch within 2 s so that it has no exponential tail at all. What does separate outcomes is the number of vertical reversals: among release pairs 0.03 to 0.3 m apart, 70% to 93% of pairs with different outcomes under `S1` and `S2`, and all of them under `S5`, differ in how many times the diver turned between rising and sinking, against 1% to 12% of pairs with the same outcome. Each cycle of the delayed feedback splits the basins once more. The roughness is real over the scales measured, but it comes from this layering on finite time, not from long-lived chaotic transients.

**Verification (Figs. 7, 9e, 9f, 10a).**
- **Integrator:** over 40 s, the position error of passive divers falls from $`9.7\times10^{-4}`$ to $`1.3\times10^{-8}`$ m as the step is halved from 1 to 0.0625 s, at order 4.0. Finning divers converge at orders 4.0 to 2.5, because quadratic drag is only once continuously differentiable where the relative velocity vanishes; their error is $`2.7\times10^{-7}`$ m at the finest step.
- **Outcomes against the time step:** between $`\Delta t = 0.1`$ and $`0.05`$ s no outcome probability changes by more than 0.007, and no strict-escape probability by more than 0.002.
- **Area preservation:** the Jacobian of the one-period tracer map departs from 1 by $`1.8\times10^{-8}`$ at $`\Delta t = 0.25`$ s, decreasing at fourth order.
- **Delay roots and nonlinear check:** the full model reproduces the linear growth rates (item 8). On 120 random gains at three delays, semi-discretization agrees with spectral collocation to $`5.6\times10^{-6}\ \mathrm{s^{-1}}`$ and direct integration to $`3.6\times10^{-3}\ \mathrm{s^{-1}}`$; the characteristic function vanishes at the computed roots to $`2\times10^{-15}`$, and collocation converges spectrally, to $`10^{-14}`$ with 8 points.
- **Flow:** the closed-form Melnikov function equals its quadrature to $`1.7\times10^{-16}`$; the finite-difference divergence of the velocity is below $`1.1\times10^{-10}\ \mathrm{s^{-1}}`$.

**10. The realistic sea (Fig. 12).** The same 4000 releases were run under every strategy in the idealized sea, with each realistic layer alone, and with all three together.

| Escape / strict escape | idealized | + boundary layer | + irregular pulsing | + turbulence 15% | all three |
|---|---|---|---|---|---|
| `S0` passive | 0.003 / 0.003 | 0.012 / 0.012 | 0.009 / 0.009 | 0.009 / 0.009 | 0.025 / 0.021 |
| `S1` swim up | 0.566 / 0.294 | 0.659 / 0.397 | 0.665 / 0.313 | 0.526 / 0.189 | 0.757 / 0.325 |
| `S2` compensator | 0.035 / 0.002 | 0.031 / 0.005 | 0.026 / 0.002 | 0.057 / 0.004 | 0.046 / 0.005 |
| `S3` along wall | 0.624 / 0.004 | 0.650 / 0.011 | 0.622 / 0.006 | 0.627 / 0.007 | 0.648 / 0.023 |
| `S4` offshore | 0.116 / 0.000 | 0.133 / 0.001 | 0.118 / 0.002 | 0.142 / 0.003 | 0.167 / 0.007 |
| `S5` along wall + compensator | 1.000 / 0.124 | 1.000 / 0.162 | 1.000 / 0.107 | 1.000 / 0.106 | 1.000 / 0.146 |

- *The ranking holds.* In every sea the sideways swim with the compensator leaves the current every time, finning up gives the best chance of arriving shallow, and the compensator alone, the offshore swim and doing nothing fail. The reef boundary layer helps the most: within 0.3, 0.5, 1 and 2 m of the reef the downflow is 0.47, 0.58, 0.74 and 0.91 of its open-water value, and finning up gains 9 percentage points of escape and 10 of safe arrival.
- *The race rule survives.* Computed from the idealized mean flow, without roughness, turbulence or irregular pulsing, the rule "escape if $`\Pi < 1`$" still matches the outcome of the sideways swim in the realistic sea for 93.7% of 24 000 divers across the 48 swimmer and gas settings (96.1% in the idealized sea).
- *Turbulence splits the two exits further.* For 300 release points on the reef face, each run in 24 independent sea states, the share of the outcome uncertainty that the release position resolves (mutual information over outcome entropy, with the Miller-Madow correction) falls with the turbulence intensity much faster for the vertical strategies: at 15% it is 0.54 for finning up and 0.47 for the compensator alone, against 0.82 for the sideways swim. For pairs of releases in the same sea state, the uncertainty exponent of finning up drops from 0.74 to 0.08 and that of the compensator from 0.56 to 0.05, so their outcome boundaries become almost space-filling, while the sideways swim keeps 0.52. Turbulence turns the layered vertical exit into a lottery and leaves the sideways race largely intact.

## Field card for divers

These numbers come from the realistic sea (Fig. 13), for the baseline diver (12 L cylinder at 100 bar, 12 L of compressible gas, fins worth 0.8 m/s in still water) caught at 6 to 14 m by a 1 m/s downcurrent. They describe the model, not the sea; they are meant to show the direction and size of each effect, not to replace training.

| If you... | leave the current | arrive safely* | end too deep | rapid ascent | gas used, median (90%) | escapes end at |
|---|---|---|---|---|---|---|
| swim along the wall and add or dump gas against sinking (`S5`) | 100% | 15% | 0% | 0% | 23 bar (27) | 24 m |
| fin straight up (`S1`) | 76% | 33% | 0% | 24% | 16 bar (43) | 5 m |
| swim along the wall (`S3`) | 65% | 2% | 35% | 0% | 23 bar (26) | 36 m |
| swim offshore (`S4`) | 17% | 1% | 12% | 71% | 11 bar (36) | 32 m |
| only work the compensator (`S2`) | 5% | 0.5% | 80% | 15% | 15 bar (28) | 5 m |
| do nothing (`S0`) | 3% | 2% | 97% | 0% | 5 bar (7) | 5 m |

\* No deeper than 18 m, no ascent faster than 10 m/min over more than 3 m, at least 42 bar left. Reaction after 5 s.

| Time before acting | 0 s | 5 s | 10 s |
|---|---|---|---|
| fin up: leave / arrive safely | 86% / 53% | 76% / 33% | 57% / 18% |
| along wall: leave | 85% | 65% | 41% |
| along wall + compensator: leave / arrive safely | 100% / 30% | 100% / 15% | 100% / 8% |

What the model suggests, in plain words:

1. **Act at once.** Every second of hesitation costs 3 to 4 percentage points of safe arrival when finning up and 4 to 5 of escape when swimming along the wall. Gas added and depth lost during the first seconds are what the current uses against you.
2. **Never rely on the compensator alone, and never wait it out.** Gas added while the current holds you down expands when it lets go; 94% of divers who only work the compensator end too deep or rise too fast.
3. **Sideways along the wall gets you out of the current; it does not get you shallow.** With the compensator used against sinking it worked in every run, but escapes end around 24 m with about 23 bar used. Plan the controlled ascent and the gas for it.
4. **Finning up is the best bet for arriving shallow, but watch the ascent.** One in four divers who fin up rises too fast once the current lets go; venting while rising is part of the strategy.
5. **Stay close to the reef.** Half a meter from the reef face the downflow is about 40% weaker than in open water.
6. **Turbulent water makes the vertical exits a lottery.** Where you start decides much less of the outcome of finning up than of swimming sideways.

## How to use, step by step

### Step 1. Check the requirements

- Python 3.9 or later.
- FFmpeg on the system path, needed only for the animations. Check with `ffmpeg -version`.
- About 200 MB of free disk space and two CPU cores for the full pipeline.

### Step 2. Get the code

```bash
git clone https://github.com/sandyherho/reef_downcurrent_escape.git
cd reef_downcurrent_escape
```

### Step 3. Create an environment and install

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[test]"
```

This installs the library with NumPy, SciPy, Matplotlib and Pillow, plus `pytest` and `pycodestyle` for the tests.

### Step 4. Run the tests

```bash
pytest
```

All 17 tests should pass in under a minute. They check the closed-form flow derivatives, incompressibility and impermeability, the smooth continuation below the cells, the Melnikov function, the lobe area against theory, area preservation, the Boyle force and terminal speed, every outcome code, the strict-escape grading, the race model, the compensator limits, the diagnostics and PEP 8 style.

### Step 5. Reproduce everything with one command

```bash
python scripts/run_all.py            # simulations, figures, report, animations
python scripts/run_all.py --no-anim  # the same without the animations
```

The full pipeline takes about two and a half hours on two cores. Results are written to `outputs/` (see [Repository layout](#repository-layout)). Simulation results are cached in `outputs/cache/`, so figures can be redrawn later without rerunning the model. Delete `outputs/cache/` to recompute from scratch.

### Step 6. Or run the pipeline stage by stage

```bash
# 1. Simulations (cached in outputs/cache/)
python scripts/compute_flow.py           # FTLE, manifolds, lobes, residence times
python scripts/compute_ensembles.py      # 6 strategies x 20 000 divers
python scripts/compute_basins.py         # exit basins and uncertainty exponents
python scripts/compute_phase.py          # sweep over Phi and S
python scripts/compute_race.py           # race numbers of the sweep releases
python scripts/compute_robustness.py     # alpha against time step and controller
python scripts/compute_delays.py         # control delay and reaction time
python scripts/compute_stability.py      # delay stability, still-water hover, PD law
python scripts/compute_chaos.py          # Lyapunov exponents, escape rates, layering
python scripts/compute_realism.py        # realistic sea, field card
python scripts/compute_verification.py   # convergence and consistency checks

# 2. Figures (PDF and 600 dpi PNG in outputs/figures/)
python scripts/fig01_model.py
python scripts/fig02_flow.py
python scripts/fig03_divers.py
python scripts/fig04_basins.py
python scripts/fig05_two_exits.py
python scripts/fig06_phase.py
python scripts/fig07_verification.py
python scripts/fig08_delays.py
python scripts/fig09_stability.py
python scripts/fig10_hover.py
python scripts/fig11_chaos.py
python scripts/fig12_realism.py
python scripts/fig13_field_card.py

# 3. Every number quoted in this README
python scripts/make_reports.py           # writes outputs/reports/results.txt

# 4. Animations (MP4 and GIF in outputs/animations/)
python scripts/anim01_water_exchange.py
python scripts/anim02_strategies.py
python scripts/anim03_one_diver.py
```

`fig01` needs no cache; `fig02` needs `compute_flow.py`, `fig03` `compute_ensembles.py`, `fig04` `compute_basins.py`, `fig05` `compute_phase.py`, `compute_race.py` and `compute_robustness.py`, `fig06` `compute_phase.py`, `fig07` both `compute_verification.py` and `compute_flow.py`, `fig08` `compute_delays.py`, `fig09` and `fig10` `compute_stability.py`, and `fig11` `compute_chaos.py` and `compute_robustness.py`.

### Step 7. Control speed and previews

- `REEF_WORKERS=1 python scripts/compute_basins.py` computes the six basin maps one after another instead of in parallel.
- `REEF_PREVIEW=40,200 python scripts/anim02_strategies.py` draws only frames 40 and 200 as PNG files, which is useful for checking the layout before a full render.

### Step 8. Run your own experiment

All parameters live in one `Config` object (`reef_downcurrent_escape/params.py`). Change any of them and pass it to `release` and `simulate`:

```python
import numpy as np
from reef_downcurrent_escape.params import Config, OUTCOMES
from reef_downcurrent_escape.diver import release, simulate

cfg = Config(U0=1.5, S=6.0)                 # stronger current, thinner suit
Y0, t0 = release(cfg, 2000, np.random.default_rng(0))
for s in range(6):                           # strategies S0 ... S5
    r = simulate(cfg, Y0, t0, s)
    p = np.bincount(r["code"], minlength=7) / r["code"].size
    print("S%d" % s, {OUTCOMES[k]: round(v, 3) for k, v in enumerate(p) if v})
```

The main fields of `Config` are `D`, `U0`, `eps` ($`\epsilon`$), `period`, `delta`, `Ly`, `mass`, `Cm`, `CdA`, `S`, `S_bcd0`, `z_neutral`, `V_swim`, `t_react`, `t_delay`, `q_inflate`, `q_vent`, `V_bcd_max`, `gas0`, `sac`, `k_work`, `z_safe`, `z_max`, `w_rapid`, `dz_rapid`, `y_out`, `t_max` and `dt`. All values are SI, except gas volumes in surface liters.

### Step 9. Follow one diver

```python
from reef_downcurrent_escape.params import Config, OUTCOMES
from reef_downcurrent_escape.diver import initial_state, simulate

cfg = Config()
Y0 = initial_state(cfg, x=3.0, y=1.0, z=10.0, t0=0.0)
r = simulate(cfg, Y0, 0.0, 5, record=10)    # S5, one frame per second
print(OUTCOMES[r["code"][0]], r["t_exit"][0], "s")
track = r["track"][:, :, 0]                  # x, y, z, vx, vy, vz, dS, gas
```

### Step 10. Predict before you simulate

```python
from reef_downcurrent_escape import theory as th
from reef_downcurrent_escape.params import Config

cfg = Config()
print(th.lobe_area(cfg.eps, cfg.omega_hat, cfg.D), "m^2")       # Melnikov lobe
print(th.optimal_omega())                                        # 2.40
print(1 / th.boyle_growth_rate(cfg.z_neutral, cfg.S, cfg.m_eff), "s")
print(th.net_sinking_force(30.0, cfg.S, cfg.z_neutral), "N at 30 m")
```

`manifolds.lobes(cfg)` computes the stable and unstable manifolds, their primary intersection points and the lobe areas for any configuration.

### Step 11. Read the outputs

| Folder | Content |
|---|---|
| `outputs/figures/` | six figures, PDF and 600 dpi PNG |
| `outputs/animations/` | three animations, MP4 and GIF |
| `outputs/data/` | CSV behind every figure panel |
| `outputs/cache/` | NPZ archives of all simulations |
| `outputs/reports/` | `results.txt`, every number quoted above |

## Repository layout

```
reef_downcurrent_escape/
├── reef_downcurrent_escape/    # the library
│   ├── params.py               # constants, Config, strategies, outcomes
│   ├── flow.py                 # pulsed two-cell flow, derivatives, FTLE
│   ├── theory.py               # Melnikov function, lobe area, Boyle force
│   ├── manifolds.py            # stable/unstable manifolds, pips, lobes
│   ├── diver.py                # diver dynamics, control, gas, outcomes
│   ├── race.py                 # reduced race model of sideways escape
│   ├── stability.py            # delayed depth control: roots, charts, checks
│   ├── diagnostics.py          # basin entropy, uncertainty exponent
│   ├── experiments.py          # flow, ensembles, basins, sweep, race, robustness
│   ├── animate.py              # the three animations
│   ├── plotting.py             # figure style, colors, video encoding
│   └── io.py                   # paths, cache, CSV, reports
├── scripts/
│   ├── compute_flow.py ... compute_verification.py
│   ├── fig01_model.py ... fig13_field_card.py
│   ├── anim01_water_exchange.py ... anim03_one_diver.py
│   ├── make_reports.py         # every number quoted above
│   └── run_all.py              # the whole pipeline
├── tests/                      # unit tests, including a PEP 8 check
├── docs/model.md               # derivations, closed forms, numerical method
└── outputs/
    ├── figures/
    ├── animations/
    ├── data/
    ├── cache/
    └── reports/
```

## Figures and animations

| Figure | Panels |
|---|---|
| `fig01_model` | (a) flow at phase 0, release region and depth limits; (b) net sinking force against depth for six gas volumes; (c) still-water sinking speed; (d) lobe area and exchange rate against $`\hat\Omega`$ |
| `fig02_flow` | (a) forward FTLE with the stable manifold; (b) backward FTLE with the unstable manifold; (c) the manifolds, primary pips and lobe; (d) fraction of water still in the wall cell |
| `fig03_divers` | (a) paths and (b) depths of one release under the six strategies; outcomes of 20 000 releases per strategy (c) with and (d) without compressible gas, strict escapes hatched |
| `fig04_basins` | outcome of every release point of the plane $`y = 0`$ for (a) `S0` to (f) `S5`, with $`S_b`$, $`S_{bb}`$ and $`\alpha`$ |
| `fig05_two_exits` | (a) escape probability against the race number, with and without drag coupling; (b) predicted against simulated escape probability per setting; (c) uncertain fraction against the release shift; (d) uncertainty exponent against the time step for on/off and smooth control |
| `fig06_phase` | (a) best strategy and (b) its probability of escape over $`\Phi`$ and $`S`$; (c) probability of escape of each strategy against $`\Phi`$; (d) to (f) the same for strict escape |
| `fig07_verification` | (a) integrator convergence; (b) lobe area against Melnikov; (c) area preservation; (d) escape and strict-escape probabilities against the time step |
| `fig08_delays` | (a) escape and strict-escape probabilities of the feedback strategies against the control delay; (b) uncertainty exponents of S1 and S2 against the control delay; (c) escape probabilities of all strategies against the reaction time; (d) accuracy of the race rule against the reaction time |
| `fig09_stability` | (a) stability chart of the PD compensator law at 3 s; (b) whole stable regions at four delays (log axes); (c) stable area against the delay; (d) fastest decay of the PD law and of speed-only control; (e) agreement of three root solvers; (f) spectral convergence |
| `fig10_hover` | (a) growth rates of the full model against linear theory; (b) porpoising amplitude against harmonic balance; (c) depth after a kick under three laws; (d) recoverable kicks; (e, f) escape and strict escape of S5 with the PD law in the downcurrent |
| `fig11_chaos` | (a) finite-time Lyapunov exponents of the divers; (b) survival of exit times and of water in the wall cell; (c) uncertainty exponent against the Kantz-Grassberger estimate; (d) layering of the basins by vertical reversals |
| `fig12_realism` | (a) downflow next to the reef with the log-law boundary layer; (b) one realization of the realistic sea; (c) sinusoidal and irregular pulsing; (d, e) escape and strict escape of every strategy in five seas; (f) race rule against the realistic sea; (g) share of outcome uncertainty resolved by the release position against turbulence; (h) uncertainty exponents in calm and turbulent water |
| `fig13_field_card` | field card in the realistic sea: (a) what happens to divers under each strategy; (b) escape and safe arrival against the time before acting; (c) gas used in bar; (d) depth at which escapes end and deepest point |

**Water trading places through lobes.** Parcels that start in the wall cell (cyan) and the offshore cell (amber) are folded into each other by the pulsation.

![Water exchange](outputs/animations/anim01_water_exchange.gif)

**One diver, six choices.** The same release under the six strategies, with a depth gauge and the gas left in bar.

![One diver](outputs/animations/anim03_one_diver.gif)

Everything drawn from data comes from the model: water parcels and divers are integrated with the model equations, outcome colors are the model outcomes, and the faint streamlines are contours of the model streamfunction. The reef wall (rock texture and corals), the light shafts, the exhaled bubbles and the shape of the diver symbol are decorative and play no part in the computation; the bubbles are drawn rising at a fixed speed from the diver's position.

## Limitations

* The flow is kinematic. It is exactly divergence-free and keeps the wall, surface and cell bottom impermeable, but it does not solve the Navier-Stokes equations, and the diver does not act on the water. The realistic layers are kinematic too: the boundary layer is a log law imposed on the streamfunction, the turbulence is a synthetic random-mode field with a fixed spectrum, homogeneous and two-dimensional in the vertical plane, that does not respond to the shear of the cells, and the irregular pulsing is a narrow-band random signal. Their parameters are representative orders of magnitude, not values fitted to a site. Real downcurrents are three-dimensional and driven by tides, waves and topography that the two-cell model represents only through its geometry and pulsation.
* The pulsation period (80 s) stands for wave groups or internal waves; tidal modulation, at periods of hours, would act as a slow change of $`U_0`$ and is not modeled.
* The diver is a single rigid body with one drag area for all directions and orientations. Body posture, finning efficiency and its dependence on direction, and fatigue are not modeled; full effort is sustained for as long as gas lasts.
* Compressible gas follows Boyle's law instantly. Neoprene compression is not perfectly elastic, the lungs are taken as held at ambient pressure by the regulator, and gas temperature is constant.
* The stability analysis linearizes at rest in still water, where quadratic drag has no first-order part; the PD law is one representative of linear laws, with the inflator and dump-valve rates as its only nonlinearity. Its gains were mapped in the downcurrent at the 3 s delay only, on a coarse 9 × 9 grid with 2000 divers per point.
* The Lyapunov exponents are finite-time values over each diver's stay, from one twin per diver, and the escape rates are fitted to short tails; the Kantz-Grassberger comparison therefore tests for a saddle, it does not measure one.
* The strategies are simple rules with fixed thresholds. The control delay (0.1 to 8 s) and the reaction time (0 to 20 s) were varied one at a time at the baseline diver, not jointly or across the swimmer and gas sweep, and the thresholds were not varied. The uncertainty exponents come from 1500 to 2000 release points each and carry standard errors of up to about 0.1, so differences between single exponents below 0.2 are not meaningful.
* The race number comes from a reduced model that freezes the distance from the wall and neglects inertia; it is a predictor of the full model, not an independent theory, and it covers only the sideways strategy without the compensator.
* The outcome thresholds (40 m, 0.3 m/s over 6 m, 5 m) are conventions of recreational diving, not physiological limits; decompression stress, narcosis and panic are not modeled.
* No result has been compared with observations of real downcurrents or divers. The results describe the model and are not dive guidance.

## Citation

If you use this code or its results, please cite the manuscript and this repository:

```bibtex
@article{herho2026downcurrent,
  author  = {Herho, Sandy H. S. and Wilopo, Mukti D. and Anwar, Iwan P. and Suwarman, Rusmawan and Puradimaja, Deny J. and Irawan, Dasapta E.},
  title   = {{A Race and a Fractal: Escaping Reef-Wall Downcurrents}},
  journal = {xxxx},
  year    = {xxxx},
  volume  = {xxxx},
  number  = {xxxx},
  pages   = {xxxx--xxxx},
  note    = {\url{https://doi.org/xxxx}}
}

@misc{herho2026downcurrentcode,
  author       = {Herho, Sandy H. S. and Wilopo, Mukti D. and Anwar, Iwan P. and Suwarman, Rusmawan and Puradimaja, Deny J. and Irawan, Dasapta E.},
  title        = {{Supplementary Materials: A Race and a Fractal: Escaping Reef-Wall Downcurrents}},
  year         = {2026},
  howpublished = {\url{https://github.com/sandyherho/reef_downcurrent_escape}},
  note         = {Version 0.0.1}
}
```

Machine-readable metadata are in `CITATION.cff`.

## Authors

* Sandy H. S. Herho: Applied Geology Research Group, Bandung Institute of Technology
* Mukti D. Wilopo: Department of Marine Sciences, University of Bengkulu
* Iwan P. Anwar: Applied and Environmental Oceanography Research Group, Bandung Institute of Technology
* Rusmawan Suwarman: Atmospheric Science Research Group, Bandung Institute of Technology
* Deny J. Puradimaja: Applied Geology Research Group, Bandung Institute of Technology
* Dasapta E. Irawan: Applied Geology Research Group, Bandung Institute of Technology

## Acknowledgments

This work was supported by the ITB 3P Research Program (Talenta Unggul Scheme), Directorate of Research and Innovation, Bandung Institute of Technology (Project ID DRI.PN-6-64-2026), and by the PPMI Research Program 2026, Faculty of Earth Sciences and Technology, Bandung Institute of Technology (Project ID FITB.PPMI-1-19-2026). The authors thank the scuba diving instructors who trained the first author: Andini Alifah (SSI PRO 124122, Mazu Divers), Jemi Godjali (INA.F00.B3.0091, POSSI Board of Instructors), Mat Ningrum (INA.F00.B1.0375, Instrument Dive Adventure), Saep Saepudin (INA.F00.B1.0396, Indonesian Navy) and Subagiyo (INA.F00.B1.0412, Indonesian Navy).

## License

MIT License. Copyright (c) 2026 Applied Geology Research Group ITB
