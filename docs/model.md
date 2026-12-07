# Model formulation, closed-form results and numerical method

This document derives every equation solved in the `reef_downcurrent_escape` library, states the closed-form results used to interpret and verify the numerics, and then describes the discretization. Units are SI, except gas volumes, which are in liters at surface pressure ("surface liters"). Depth `z` is positive downward from the sea surface, `x` is the distance offshore from the wall face and `y` the distance along the wall from the center of the downcurrent.

## 1. The water

### 1.1 Streamfunction of the two cells

In the vertical plane through the center of the downcurrent, with `X = x/D` and `Z = z/D`, the flow is described by the streamfunction

$$\psi(x, z, t) = \frac{U_0 D}{\pi}\,\sin\!\big(\pi f(X, t)\big)\,h(Z), \qquad f = a(t)X^2 + \big(1 - 2a(t)\big)X, \qquad a(t) = \epsilon\sin\omega t ,$$

with the velocity

$$u = -\frac{\partial \psi}{\partial z}, \qquad w = \frac{\partial \psi}{\partial x} ,$$

so that `u` is positive offshore and `w` positive downward. Any velocity derived from a streamfunction in this way is divergence-free, `∂u/∂x + ∂w/∂z = 0`.

Inside the cells, `0 ≤ Z ≤ 1`, the vertical profile is `h(Z) = sin(πZ)`. With `ε = 0` the flow consists of two steady, counter-rotating cells of width and depth `D`: in the wall cell (`0 < X < 1`) the water sinks along the wall face, turns offshore near the cell bottom, rises along `X = 1` and returns toward the wall near the surface; the offshore cell (`1 < X < 2`) turns the other way. The peak speed is `U_0`. The wall `X = 0`, the surface `Z = 0`, the cell bottom `Z = 1` and the outer edge `X = 2` are streamlines, so water does not cross them. Beyond `X = 2` the velocity is set to zero; divers that reach it have left the system.

The pulsation `a(t)` moves the internal boundary of the cells. At any instant the boundary is where `f(X, t) = 1`; at `a = ε` it sits at `X = (2ε − 1 + (1 + 4ε²)^{1/2})/(2ε)`, which is `X = 1.24` for `ε = 0.25`. The flow is the classical pulsed double gyre of chaotic-advection studies, placed against a wall and given dimensions of a reef-wall downcurrent.

### 1.2 Continuation below the cells

Below the cells, `Z > 1`, the profile is continued as

$$h(Z) = -\pi s\left(1 + \frac{s}{\delta}\right)e^{-s/\delta}, \qquad s = Z - 1 .$$

At `s = 0` this gives `h = 0`, `h' = −π` and `h'' = 0`, matching `sin(πZ)` and its first two derivatives, so the velocity and its first derivatives are continuous across the cell bottom. The horizontal velocity below the cells is proportional to

$$h'(Z) = -\pi\, e^{-y}\,(1 + y - y^2), \qquad y = s/\delta ,$$

which keeps its sign down to `y = (1 + √5)/2 = 1.62` and reaches its largest reversed value at `y = 3`, where `|h'|/π = 5e^{-3} = 0.25`. With `δ = 0.2` the circulation fades over a few multiples of `δD = 6 m` below the 30 m cell bottom, and no reversal occurs above 39.7 m.

### 1.3 Along-wall structure

The downcurrent has a finite span along the wall. The full velocity is

$$\mathbf u = g(y)\,\big(u_2(x, z, t),\ 0,\ w_2(x, z, t)\big), \qquad g(y) = \mathrm{sech}^2(y/L_y),$$

where `u_2, w_2` are the plane velocities of Section 1.1. Because there is no along-wall component and `g` does not depend on `x` or `z`, the field stays exactly divergence-free. Water parcels keep their `y`; a diver who swims along the wall leaves the downcurrent.

### 1.4 Acceleration of the water

The diver feels the pressure gradient of the water through its material acceleration. With `v = 0`,

$$\frac{D\mathbf u}{Dt} = g\,\frac{\partial \mathbf u_2}{\partial t} + g^2\left(u_2\frac{\partial \mathbf u_2}{\partial x} + w_2\frac{\partial \mathbf u_2}{\partial z}\right).$$

All derivatives are evaluated in closed form (`flow.gradients_2d`). Writing `σ_f = sin πf`, `γ_f = cos πf`, `f_X = 2aX + 1 − 2a`, `f_t = ȧ(X² − 2X)`, `f_{Xt} = ȧ(2X − 2)`:

$$u_2 = -\frac{U_0}{\pi}\sigma_f h', \quad w_2 = U_0\gamma_f f_X h,$$
$$\partial_x u_2 = -\frac{U_0}{D}\gamma_f f_X h', \quad \partial_z u_2 = -\frac{U_0}{\pi D}\sigma_f h'', \quad \partial_t u_2 = -U_0\gamma_f f_t h',$$
$$\partial_x w_2 = \frac{U_0}{D}\left(-\pi\sigma_f f_X^2 + 2a\gamma_f\right)h, \quad \partial_z w_2 = \frac{U_0}{D}\gamma_f f_X h', \quad \partial_t w_2 = U_0 h\left(-\pi\sigma_f f_t f_X + \gamma_f f_{Xt}\right).$$

## 2. Lobe transport between the cells

### 2.1 The unperturbed heteroclinic orbit

In the advective time `s = U_0 t / D` and with `ψ̂ = ψ/(U_0 D)`, the steady flow (`ε = 0`) has hyperbolic stagnation points where the cell boundary `X = 1` meets the surface and the cell bottom. Along `X = 1`, `dZ/ds = −sin(πZ)`, whose solution from the bottom point to the surface point is

$$Z_0(s) = \frac{2}{\pi}\arctan\!\left(e^{-\pi s}\right), \qquad \sin\pi Z_0 = \mathrm{sech}\,\pi s, \qquad \cos\pi Z_0 = \tanh\pi s .$$

### 2.2 Melnikov function

To first order in `ε`, `ψ̂ = ψ̂_0 + ε ψ̂_1 sin(Ω̂ s)` with

$$\hat\psi_0 = \frac{1}{\pi}\sin\pi X\sin\pi Z, \qquad \hat\psi_1 = (X^2 - 2X)\cos(\pi X)\sin\pi Z, \qquad \hat\Omega = \frac{\omega D}{U_0} .$$

The Melnikov function is the integral of the Poisson bracket `{ψ̂_0, ψ̂_1} = ∂_X ψ̂_0 ∂_Z ψ̂_1 − ∂_Z ψ̂_0 ∂_X ψ̂_1` along the orbit. On `X = 1`, `∂_Z ψ̂_0 = 0`, `∂_X ψ̂_0 = −sin πZ` and `∂_Z ψ̂_1 = π cos πZ`, so

$$M(s_0) = -\pi\epsilon\int_{-\infty}^{\infty}\mathrm{sech}(\pi s)\tanh(\pi s)\,\sin\!\big(\hat\Omega(s + s_0)\big)\,ds .$$

The integrand without the sine is odd, so only `cos(Ω̂ s_0) sin(Ω̂ s)` survives. With `∫ sech(as) tanh(as) sin(ks) ds = (πk/a²) sech(πk/2a)`, obtained by one integration by parts from `∫ sech(as) e^{iks} ds = (π/a) sech(πk/2a)`,

$$M(s_0) = -\epsilon\,\hat\Omega\,\mathrm{sech}\!\left(\frac{\hat\Omega}{2}\right)\cos(\hat\Omega s_0).$$

`M` has simple zeros for every `Ω̂ > 0`, so the stable and unstable manifolds intersect transversally for all small `ε > 0`: the boundary between the cells breaks into a heteroclinic tangle and water is exchanged through lobes.

### 2.3 Lobe area and exchange rate

For an area-preserving flow the area of the lobe between two consecutive primary intersection points is, to first order, the integral of `|M|` between consecutive zeros:

$$\mu = \int_0^{\pi/\hat\Omega} |M(s_0)|\,ds_0\,D^2 = 2\epsilon\,\mathrm{sech}\!\left(\frac{\hat\Omega}{2}\right)D^2 .$$

One lobe crosses in each direction per period `T = 2π/ω`, so the area exchanged per unit time is `μ/T ∝ Ω̂ sech(Ω̂/2)`, which is largest where `(Ω̂/2) tanh(Ω̂/2) = 1`, i.e. at `Ω̂* = 2.40`. Slow pulsations exchange large lobes rarely and fast pulsations average out; the baseline (`Ω̂ = 2.36`) sits at the maximum.

## 3. The diver

### 3.1 Equation of motion

The diver is a rigid body of mass `m` (diver and equipment) displacing the volume `V = m/ρ` at the trim depth. Following the reduced Maxey–Riley equation for a body much larger than the viscous length scale, but keeping quadratic drag because the Reynolds number is of order `10^6`,

$$(m + C_m\rho V)\frac{d\mathbf v}{dt} = (1 + C_m)\rho V\frac{D\mathbf u}{Dt} + \tfrac12\rho\,C_dA\,|\mathbf u - \mathbf v|(\mathbf u - \mathbf v) + B(z, \Delta S)\,\mathbf e_z + T\,\mathbf e_s ,$$

where `v` is the diver's velocity, `C_m` the added-mass coefficient, `C_dA` the drag area, `e_z` the downward unit vector, `T` the fin thrust and `e_s` its direction. The term `ρV Du/Dt` is the pressure-gradient force of the undisturbed flow and `C_m ρV Du/Dt` the added-mass part. The history (Basset) force is neglected; it is small compared with quadratic drag at these Reynolds numbers.

### 3.2 Boyle's law and the net sinking force

The diver carries `S` surface liters of compressible gas, in the neoprene cells of the wetsuit and in the buoyancy compensator; the lungs are excluded because the regulator keeps their volume at ambient pressure. At depth `z` this gas occupies `S/(1 + z/H)`, with `H = p_atm/(ρg) = 10.08 m`. The diver is trimmed neutral at `z_n`, so `m = ρ(V_body + S/(1 + z_n/H))`, and the net downward force is

$$B(z, \Delta S) = \rho g\left[\frac{S}{1 + z_n/H} - \frac{S + \Delta S}{1 + z/H}\right],$$

with `ΔS` the gas added to (or vented from) the compensator. Then

$$\frac{\partial B}{\partial z} = \frac{\rho g S}{H(1 + z/H)^2} > 0 :$$

the deeper the diver, the heavier. Neutral buoyancy is an unstable equilibrium.

### 3.3 Linear Boyle instability

At rest in still water quadratic drag vanishes to first order, so a small displacement `ζ` from `z_n` obeys `m_eff ζ'' = (∂B/∂z) ζ`, with `m_eff = m + C_m ρV`, and grows with the rate

$$\lambda_B = \sqrt{\frac{\rho g S}{m_{\rm eff} H (1 + z_n/H)^2}} .$$

For the baseline diver, `1/λ_B = 7.8 s`.

### 3.4 Terminal sinking speed and stall depth

Once drag has built up, a passive diver in still water sinks at the speed where drag balances `B`:

$$w_\infty(z) = \sqrt{\frac{2B(z)}{\rho\,C_dA}} .$$

Finning straight up at full thrust `T = ½ρC_dA V_swim²` against a downward current `W` stalls where `T − ½ρC_dA W² = B(z)`, i.e. at

$$z_{\rm stall} = H\left[\frac{\rho g S}{\rho g S/(1 + z_n/H) - T_{\rm eff}} - 1\right], \qquad T_{\rm eff} = \tfrac12\rho C_dA\,(V_{\rm swim}^2 - W^2).$$

When `W ≥ V_swim` no finning effort can make progress upward against the current alone.

### 3.5 Gas and buoyancy compensator

The compensator gas and the cylinder gas follow

$$\frac{d\Delta S}{dt} = q_{\rm in}\,\chi_{\rm in} - q_{\rm vent}\left(1 + \frac{z}{H}\right)\chi_{\rm vent}, \qquad \frac{dG}{dt} = -\,\mathrm{SAC}\left(1 + \frac{z}{H}\right)(1 + k\,\chi_{\rm fin}) - q_{\rm in}\chi_{\rm in},$$

where `χ_in`, `χ_vent` and `χ_fin` are 1 while inflating, venting or finning and 0 otherwise, `q_in` is the inflator delivery (surface liters per second), `q_vent` the dump-valve flow (liters at ambient pressure per second), `SAC` the surface air consumption at rest and `k` the extra consumption at full effort. Inflating draws gas from the cylinder. The over-pressure valve limits the compensator volume, `(S_bcd,0 + ΔS)/(1 + z/H) ≤ V_bcd,max`, and venting stops when the compensator is empty, `ΔS ≥ −S_bcd,0`.

### 3.6 Strategies

Every strategy starts after the reaction time `t_react`.

| Code | Name | Fins | Compensator |
|---|---|---|---|
| S0 | passive | none | none |
| S1 | swim up | full effort up, paused while rising faster than `w_vent` | none |
| S2 | compensator | none | inflate when sinking faster than `w_inflate`, vent when rising faster than `w_vent` |
| S3 | swim along wall | full effort along `y`, away from the center | none |
| S4 | swim offshore | full effort along `x` | none |
| S5 | along wall + compensator | as S3 | as S2 |

All decisions that depend on the vertical velocity use its value `t_delay` seconds earlier, which models the time needed to read a depth gauge or feel the change and act on it.

### 3.7 Outcomes

A trajectory ends at the first of the following events, checked in this order of priority after every step:

1. **out of gas**: `G ≤ 0`;
2. **too deep**: `z > z_max`;
3. **rapid ascent**: an uninterrupted ascent faster than `w_rapid` over more than `Δz_rapid`;
4. **escaped upward**: `z < z_safe`;
5. **escaped along the wall**: `|y| > y_out`;
6. **escaped offshore**: `x > 2D`;
7. **unresolved**: none of these within `t_max`.

Outcomes 4 to 6 are escapes; 1 to 3 are harmful.

An escape only means that the diver left the downcurrent; the run stops there. Escapes are graded by a strict test that does not end a run: an escape is strict if the diver leaves no deeper than `z_strict = 18 m`, has never risen faster than `w_strict = 10 m/min` without a pause over more than `Δz_strict = 3 m` (tracked with a second ascent accumulator alongside the one for rapid ascent), and keeps at least `G_strict = 500` surface liters of gas.

### 3.8 Reduced model of sideways escape: the race number

A diver swimming along the wall (S3) leaves the downcurrent if the along-wall distance `y_out` is covered before the depth limit `z_max` is passed. A reduced model keeps three ingredients: the downward water velocity at the diver, `g(y) w(x_0, z, t)` with the distance from the wall frozen at its release value; Boyle's law through `B(z)`; and the coupling of swimming and sinking through quadratic drag.

For a steady drag balance the slip velocity `r` of the diver relative to the water satisfies `½ρC_dA |r| r = (T, B)`, with `T` the fin thrust along the wall and `B` the net sinking force. Hence

$$|\mathbf r| = \sqrt{\frac{F}{\tfrac12\rho C_dA}}, \qquad F = \sqrt{T^2 + B^2}, \qquad v_y = \frac{T}{F}|\mathbf r|, \qquad w_r = \frac{B}{F}|\mathbf r| .$$

Swimming slows sinking: for `T ≫ B`, `w_r ≈ B / (½ρC_dA V_swim)`, smaller than the still-water value `(2B/(ρC_dA))^{1/2}` by the factor `(B/T)^{1/2}`. The reduced equations

$$\frac{dy}{dt} = \pm v_y, \qquad \frac{dz}{dt} = g(y)\,w(x_0, z, t) + w_r ,$$

are integrated without stopping, with explicit Euler steps of 0.1 s and `T = 0` before the reaction time. The first time `|y| > y_out` is `t_side`, the first time `z > z_max` is `t_deep`, and the race number is

$$\Pi = \frac{t_{\rm side}}{t_{\rm deep}} ,$$

with `Π = 0` if the diver never passes the depth limit and `Π = ∞` if it never leaves sideways. The prediction is escape for `Π < 1`. Dropping the coupling, so that the diver swims at `V_swim` and sinks at the still-water terminal speed independently, gives the uncoupled race number used as a control.

### 3.9 Delayed depth control at the neutral depth

**Linearization.** Let `ζ = z − z_n` and let `σ` be the gas added to the compensator (surface liters). Expanding the net sinking force of Section 3.2 about `ζ = 0`, `σ = 0`, and noting that quadratic drag has no first-order part at rest,

$$m_{\rm eff}\,\zeta'' = \kappa\,\zeta - c\,\zeta' - \beta\,\sigma, \qquad \kappa = \frac{dB}{dz}\Big|_{z_n}, \qquad \beta = \frac{\rho g}{1 + z_n/H},$$

with `c = 0` for a hovering diver and `c > 0` standing for linear damping such as sculling.

**Control law.** The compensator acts on the vertical motion `τ` seconds earlier. In rate form,

$$\sigma'(t) = K_p\,\zeta'(t-\tau) + K_d\,\zeta''(t-\tau) \quad\Longrightarrow\quad \sigma(t) = K_p\,\zeta(t-\tau) + K_d\,\zeta'(t-\tau),$$

a delayed proportional-derivative (PD) law on depth. The threshold rule of `S2`, which inflates or vents according to the vertical speed alone, has `K_d = 0` in its linear part: delayed *proportional* control of depth.

**Scaled equation.** With `ω_B = (κ/m_eff)^{1/2}`, time in units of `1/ω_B`, `θ = ω_B τ`, `P = βK_p/κ`, `D = βK_d ω_B/κ` and `g = c/(2 m_eff ω_B)`,

$$\zeta'' + 2g\zeta' - \zeta + P\,\zeta(t-\theta) + D\,\zeta'(t-\theta) = 0, \qquad \chi(s) = s^2 + 2gs - 1 + (P + Ds)\,e^{-s\theta}.$$

This is the delayed PD-controlled inverted pendulum. Hovering is asymptotically stable if all roots of `χ` have negative real parts.

**D-subdivision.** A real root crosses the imaginary axis at `s = 0` on the line `P = 1`. A pair crosses at `s = ±iW` where `χ(iW) = 0`; separating real and imaginary parts and solving the linear system for `(P, D)` gives

$$P(W) = (1 + W^2)\cos W\theta + 2gW\sin W\theta, \qquad D(W) = \frac{(1 + W^2)\sin W\theta - 2gW\cos W\theta}{W}.$$

For `g = 0` the stable region is bounded by `P = 1` (where `W → 0`, `D → θ`) and the arc of this curve up to its first return to `P = 1`. As `θ` grows the arc closes onto the point `(1, θ)`, and the region vanishes at `θ_c = √2`, i.e. `τ_c = √2/ω_B`. On `D = 0` with `g = 0` the characteristic function `s² − 1 + Pe^{−sθ}` has a root with positive real part for every `P` and every `θ > 0`, so speed-only control cannot hold an undamped diver at any delay.

**Harmonic balance of porpoising.** Beyond the Hopf part of the boundary the full model settles on a limit cycle. Quadratic drag `½ρC_dA|v|v` on `ζ = A sin ωt` has the first harmonic of a linear damper with `c = (4/3π) ρ C_dA A ω`. The cycle sits where this damping returns the root pair to the imaginary axis: with `g*` the solution of `max Re s(P, D, θ, g*) = 0` and `W` the imaginary part of that root,

$$A = \frac{3\pi\, g^*\, m_{\rm eff}}{2\rho C_dA\, W}, \qquad T = \frac{2\pi}{W\omega_B}.$$

Because the equivalent damping is proportional to `A`, the amplitude grows linearly, not as a square root, with the distance past the boundary.

**Nonlinear law in the full model.** With `bcd_law = "pd"` the inflation rate is `K_p w(t−τ) + K_d w'(t−τ)`, the delayed acceleration taken as a backward difference of the delayed velocities, and is cut at the inflator rate `q_inflate` and the dump-valve rate `q_vent(1 + z/H)`.

### 3.10 The realistic sea

Three optional layers act on the water seen by the divers (`flow.realistic_gradients`). Tracers, manifolds and the Melnikov analysis keep the idealized flow.

**Reef boundary layer.** Any streamfunction gives a divergence-free velocity, so friction at the reef is introduced by multiplying the idealized streamfunction `ψ` by a factor of `x` alone. With the log-law profile

$$\phi(x) = \min\left\{1,\ \frac{\ln(1 + x/z_0)}{\ln(1 + \delta_{bl}/z_0)}\right\}, \qquad \Phi(x) = \int_0^x \phi\,dx', \qquad b(x) = \frac{\Phi(x)}{x},$$

the new streamfunction is `bψ`. Because `ψ` vanishes on the wall and `ψ ≈ ψ_x x` next to it, the downflow `w = ∂_x(bψ) = bw + b'ψ` tends to `φ(x) w(0)`: the log law, exactly. Inside the layer `Φ = [(x + z_0) ln(1 + x/z_0) − x]/ln(1 + δ_bl/z_0)`; beyond it `b = 1 − Δ/x` with the displacement thickness `Δ = δ_bl − Φ(δ_bl)`. The streamlines `ψ = 0` (wall, surface, cell boundary, cell bottom) are kept. The velocity derivatives follow from the product rule, e.g. `w_x = b''ψ + 2b'w + bw_x`, `w_z = −b'u + bw_z`, `w_t = bw_t + b'ψ_t`.

**Irregular pulsing.** The pulsation becomes, for each diver,

$$\tilde a(t) = \frac{\epsilon}{\sqrt J}\sum_{j=1}^{J}\sin(\omega_j t + \varphi_j), \qquad \omega_j = \omega(1 + \beta\,\xi_j),\quad \xi_j \sim N(0, 1),$$

with the rms `ε/√2` of the sinusoid. It is limited softly, `a = ã (1 + (ã/0.45)^8)^{−1/8}`, which changes values below 0.25 by less than 0.2% and keeps `|a| < 0.45` so that `f(X, t)` stays monotone.

**Turbulence.** A synthetic field is added to the streamfunction,

$$\psi' = m(x)\sum_{n=1}^{M} A_n \sin(\mathbf k_n\cdot\mathbf x + \omega_n t + \varphi_n), \qquad m(x) = (1 - e^{-x/\ell})^2,$$

with `M = 32` wavenumbers spread log-uniformly (stratified) between `2π/L_max` and `2π/L_min`, random directions, and amplitudes `A_n = 2 u' w_n^{1/2}/k_n`, where the weights `w_n ∝ k_n^{−2/3}` give a Kolmogorov `k^{−5/3}` spectrum and `Σ w_n = 1`, so that each velocity component has rms `u' = I U_0`. The frequencies `ω_n = k_n u'(k_n/k_min)^{−1/3} ξ_n` follow the eddy-turnover rate of Kolmogorov scaling. `m` and `m'` vanish at the wall, so the turbulence is at rest there. Velocities and derivatives are sums over the modes, e.g. `u' = −m Σ A k_z cos θ`, `w' = m Σ A k_x cos θ + m' Σ A sin θ`.

**Realizations.** `make_sea(cfg, n)` draws the random parts of all `n` divers from a generator seeded by `(sea_seed, n)`. Two ensembles of the same size therefore see the same realization diver by diver, which is what the uncertainty exponent requires: a pair of releases a distance `δ` apart shares its sea state.

**Units for divers.** Gas is carried in surface liters and reported as cylinder pressure, `p = V/V_cyl`, with `V_cyl = 12` L (`Config.to_bar`): 1200 L is 100 bar and the strict reserve of 500 L is 41.7 bar. One surface liter of gas lifts about 1 kg in sea water at the surface; forces are also given in kilograms-force (`F/g`).

## 4. Diagnostics

### 4.1 Finite-time Lyapunov exponent

The forward FTLE over the horizon `τ` is `σ = (1/τ) ln √λ_max(C)`, with `C = (∇F)ᵀ∇F` the Cauchy–Green tensor of the flow map `F` from `t_0` to `t_0 + τ`; `∇F` is computed by centered differences of advected grid points. Ridges of the forward FTLE approximate stable manifolds, ridges of the backward FTLE unstable manifolds.

### 4.2 Manifolds and lobes

On the surface the hyperbolic trajectory repels along `x`; it is found by integrating `dx/dt = u(x, 0, t)` backward from `t_0 + 6T`. At the bottom it attracts and is found forward from `t_0 − 6T`. The unstable manifold of the bottom trajectory is computed by integrating 2000 seeds placed at heights `10^{-9}D` to `10^{-2}D` above it forward over `2T`; the stable manifold of the surface trajectory by integrating seeds below it backward over `2T`. Gaps larger than 5 cm are filled by integrating intermediate seeds. The intersections of the two polylines are found segment by segment. A pip is primary if no other pip lies both on the unstable segment from the bottom trajectory to it and on the stable segment from the surface trajectory to it. The lobe between two consecutive primary pips is the polygon formed by the two manifold segments between them, and its area follows from the shoelace formula.

### 4.3 Basin entropy and uncertainty exponent

For a map of outcomes on a grid, divided into boxes of `n × n` cells, the basin entropy is the mean over boxes of `S_i = −Σ_j p_{ij} ln p_{ij}`, where `p_{ij}` is the fraction of cells of box `i` with outcome `j`; the boundary basin entropy `S_bb` averages only over boxes with more than one outcome. Here `n = 5`.

The uncertainty exponent `α` is the slope of `ln f(δ)` against `ln δ`, where `f(δ)` is the fraction of random release points whose outcome differs from that of at least one of the points shifted by `±δ` in `x`. A smooth boundary gives `α = 1`; a fractal boundary of dimension `d` in the plane gives `α = 2 − d < 1`. To separate the dynamics from the discretization, `α` is recomputed at time steps of 0.1, 0.05 and 0.025 s, with the on/off control rules and with smooth ones in which every switch `H(q)` is replaced by the logistic function `(1 + tanh(q/2w))/2` of width `w = 0.02 m s^-1`.

### 4.4 Lyapunov exponents, escape rates and the Kantz–Grassberger test

Each release is paired with a twin displaced by `d_0 = 1 µm` offshore. The finite-time Lyapunov exponent of a diver is `λ = ln(d(t*)/d_0)/t*`, with `d` the distance between the twins and `t*` the earlier of the exit time and the time at which `d` first exceeds 1 cm. The escape rate `κ` is the slope of `−ln P(T > t)` between the median and the 95th percentile of the exit times, and is left undefined if these lie less than 10 s apart. For water parcels the twin separation is renormalized to `d_0 = 10^{-7}` m after every period, and `λ` is the mean logarithmic growth along parcels that stayed at least five periods before leaving.

For a hyperbolic chaotic saddle of an invertible map of the plane, the Kantz–Grassberger relation gives the partial information dimension of the stable manifold along the unstable direction as `1 − κ/λ`, so the uncertainty exponent of a basin boundary formed by that manifold is `α = κ/λ`. Agreement of `α` with `κ/λ` supports a saddle; a large disagreement rules it out as the origin of the boundary.

**Reversal layering.** The number of vertical reversals of a diver is the number of sign changes of its vertical velocity, sampled every second after the reaction time. For release pairs a distance `δ` apart, the fraction of pairs whose reversal numbers differ is compared between pairs with different outcomes and pairs with the same outcome.

### 4.5 Position information

For `N` release points, each run in `K` independent sea states, let `p(o)` be the outcome distribution of all `NK` runs and `p(o|x_i)` that of the `K` runs at point `x_i`. With plug-in entropies corrected by the Miller-Madow term `(m − 1)/(2n ln 2)` bits (`m` occupied outcomes, `n` runs),

$$H(O) = -\sum_o p(o)\log_2 p(o), \qquad H(O\mid X) = \frac1N\sum_i H\big(p(\cdot\mid x_i)\big), \qquad R = \frac{H(O) - H(O\mid X)}{H(O)}.$$

`R` is the mutual information between the release position and the outcome as a share of the outcome entropy: 1 if the position decides the outcome, 0 if the outcome is independent of it. `H(O|X)` is capped at `H(O)`.

## 5. Numerical method

### 5.1 Time stepping

Water parcels and divers are integrated with the classical fourth-order Runge–Kutta method. The diver state is `(x, y, z, v_x, v_y, v_z, ΔS, G)`. Fin thrust and compensator commands are evaluated at the beginning of each step and held over it (zero-order hold); the vertical velocity used by the commands is read from a ring buffer of `t_delay/Δt + 1` steps. After each step:

* the wall is impermeable: if `x < 0.3 m`, then `x = 0.3 m` and `v_x = max(v_x, 0)`;
* the compensator is clipped to the volume limit of its over-pressure valve and to empty;
* the outcomes of Section 3.7 are checked, and finished divers are removed from the active set.

The production step is `Δt = 0.1 s` for divers and `0.5 s` for water parcels.

### 5.2 Accuracy

* **Diver integrator.** Over 40 s, against a run with `Δt = 1/128 s`, passive divers converge at order 4.0; finning divers converge at orders between 4.0 and 2.5, because quadratic drag is only once continuously differentiable where the relative velocity vanishes. Divers that touch the wall or cross the surface are excluded, since those events are not smooth.
* **Outcome probabilities.** Between `Δt = 0.1` and `0.05 s` no outcome probability of any strategy changes by more than 0.007, and no strict-escape probability by more than 0.002.
* **Area preservation.** The Jacobian of the one-period tracer map departs from 1 by `1.8 × 10^{-8}` at `Δt = 0.25 s`, decreasing at fourth order.
* **Lobes.** The numerical lobe area matches the Melnikov prediction with a relative difference that scales as `ε^{1.96}`, the expected second-order error, from `2 × 10^{-5}` at `ε = 0.005` to `4 × 10^{-2}` at `ε = 0.25`.

### 5.3 Ensembles

Releases are drawn uniformly on the wall face (`1 ≤ x ≤ 6 m`, `6 ≤ z ≤ 14 m`, `|y| ≤ 12.5 m`) at a uniformly random pulsation phase, with the diver moving with the water. All strategies of an experiment use the same releases, so differences between strategies are not sampling noise. Basin maps use releases on the plane `y = 0` at phase 0. All arrays are vectorized with NumPy; no compiled extension is needed.

### 5.4 Characteristic roots of the delay equation

The scaled equation is written as `y' = A_0 y(t) + A_1 y(t − θ)` with `y = (ζ, ζ')`. The infinitesimal generator of its solution semigroup is collocated at the `N + 1` Chebyshev points of `[−θ, 0]`: the rows of the matrix hold the Chebyshev differentiation of the history, except the first, which holds `A_0 y(0) + A_1 y(−θ)`. Its eigenvalues approximate the rightmost characteristic roots with spectral accuracy and are refined by Newton iteration on `χ`. Two independent checks are used. First-order semi-discretization interpolates the delayed term linearly over steps `h = θ/r` (`r = 80`), forms the step map exactly with one augmented matrix exponential, and takes `ln μ/h` with `μ` its spectral radius. Direct integration uses the classical Runge–Kutta method with `h = θ/200` and linear interpolation of the history at half steps, and fits the growth of the envelope of `ζ`. Stability charts use `N = 16`; single roots use `N = 24`.
