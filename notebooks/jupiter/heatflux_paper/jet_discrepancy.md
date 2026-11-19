# Why do dinosaur and Isca disagree on the jets? (one page, 2026-11-06)

Setup: T85 "small Jupiter" (radius 25,559 km, Ω = 1.01e-4 s⁻¹, g = 7.77),
grey radiation (Schneider & Liu), dry convection, near-surface drag
(`zero_eq_drag`), 3 bar, 5.7 W m⁻² internal flux, del_flux = 0. dinosaur
started from Isca's spun-up global-mean T(p) and run 40,000 days; the
thermal state matches Isca (global-mean T within 1.3 K, TOA balance exact),
the circulation does not.

## The discrepancy (equilibrated, 40,000 d)

| | dinosaur | Isca |
|---|---|---|
| KE (J kg⁻¹, cos-weighted) | ~500 | 293 |
| prograde jets near ±24° (1 bar) | ~60 m s⁻¹ (75 aloft) | none (≤ 6; whole-field max +7.6) |
| equatorial jet (1 bar) | −51 m s⁻¹ (retrograde) | −68 m s⁻¹ (retrograde) |
| polar T above 0.1 bar (> 70°) | 108 K | 119 K |
| eddy heat transport peak | 36° | 15° |

## Every test so far (branches from the 40,000-day state)

Response directions over 500–1,000 days; jets took ~30,000 days to form,
so these are tendencies, not equilibria. "→ Isca" means the change moves
that quantity towards Isca's value.

| change | ±24° jets | equatorial jet | KE | polar upper T |
|---|---|---|---|---|
| + Isca's sponge (0.5 d above 0.16 bar) | 59 → 47–51, still strong | unchanged (−50) | 493 → ~200 | **108 → 118 (= Isca)** |
| + sponge, Isca κ/c_p (0.3034 / 12,360) instead of 0.29 / 13,000 | → 45 (−12 % vs dinosaur κ) | unchanged | → 189 | 119 |
| + sponge, Isca κ/c_p, momentum vertical diffusion | no effect (45) | no effect | no effect | no effect |
| + sponge, Isca κ/c_p, heat vertical diffusion | stronger (61) | −54 | ↑ 521 | overshoots, 149 |
| + sponge + heat & momentum diffusion, dinosaur κ | stronger (72 at 1,000 d) | **−67 (≈ Isca)** | ↑ 681 | overshoots, 149 |
| + sponge, Isca κ/c_p, Isca's exact spectral filter | **stronger, 45 → 70** | weaker, −32 | 256 | 118 |
| half time step (dt 300 s instead of 600 s), no other change (days 800–1,000) | no effect (59.3 → 58.0 over 1,000 d) | no effect (−50 → −49) | no effect (494 → 486, < 2 %) | no effect (108) |

## Drag everywhere, both codes (Stephen, 2026-11-10)

Both models with zero_eq_drag = False (drag also within 32.9° of the
equator), otherwise as their references. Isca: the existing 27,000-d run
(last 10 runs). dinosaur: a 15,000-d branch from the 40,000-d state (no
sponge, dinosaur κ/c_p). KE is nearly level at the end: 57 over the last
2,500 d vs 56 over the last 1,000 d. Metrics are at 1 bar unless stated.

| | ±24° jets (max 15–35°) | equatorial jet | KE | polar T, p < 0.1 bar | eddy heat transport peak (vT) | global-mean T(p) RMS |
|---|---|---|---|---|---|---|
| dinosaur, eq drag off (40k) | 59 | −51 | 496 | 108 | 2.8 PW at 36° | 1.32 K |
| Isca, eq drag off | ≤ 6 | −68 | 293 | 119 | 4.2 PW at 15° | — |
| **dinosaur, drag everywhere** | **12** | **−6** | **57** | 108 | **3.1 PW at 36°** | 1.54 K |
| **Isca, drag everywhere** | **7** | **−4** | **9** | 118 | **3.0 PW at 40°** | — |

With drag everywhere, the lower-level circulations nearly agree: weak jets
at 1 bar, a weak equatorial jet, and the same eddy heat transport (peak
3.1 vs 3.0 PW at 36–40°). So most of the 1-bar jet discrepancy lives in
the drag-free equatorial band. **What remains is upper-level:** dinosaur
keeps 55–60 m/s high-latitude jets near 56–64° aloft (Isca ≤ 3), which hold
most of its KE, and its polar upper atmosphere is 10 K colder. Both are the
signature of the missing sponge (the sponge alone fixed the polar T
exactly in the 40k tests).

**Drag everywhere + Isca's sponge** (2,000-d branch from the end of the
15,000-d run, last 500 d; KE 13 → 11, still easing):

| | jet max at 1 bar (lat) | equatorial jet | KE | polar T | max u at \|lat\| > 50°, any level | eddy heat transport peak | T(p) global RMS | zonal-mean T RMS below sponge |
|---|---|---|---|---|---|---|---|---|
| dinosaur, drag everywhere | 12 (24°) | −6 | 56 | 107 | 62 | 3.1 PW at 36° | 1.54 K | — |
| **dinosaur, drag everywhere + sponge** | **9.4 (20°)** | **−6** | **11** | **117.7** | **5** | **3.0 PW at 33°** | **1.52 K** | **1.95 K (max 6 K)** |
| Isca, drag everywhere | 10.2 (10.5°) | −4 | 9 | 118.4 | 4 | 3.0 PW at 40° | — | — |

**Close match.** The sponge removes dinosaur's upper-level high-latitude
jets and fixes the polar temperature. KE (11 vs 9), jet speed (9.4 vs 10.2)
and eddy heat transport (3.0 vs 3.0 PW) now agree. Against the plan's
Stage-1 criteria:
- zonal-mean T (1.95 K below the sponge; limit 3 K): **pass**
- jet speed (8 %; limit 15 %): **pass**
- KE (22 %, still easing; limit 20 %): **borderline**
- global-mean T (1.52 K; limit 1 K): **fail**, probably the known κ/c_p
  difference
- jet latitude (20° vs 10.5°, about 7 rows on a 1.4° grid, for weak
  ~10 m/s jets): **fail**

**+ Isca κ/c_p** (1,000 d from the end of the drag-everywhere run, with
sponge; days 500–1,000): KE 8.8 (Isca 9.4), equatorial jet −4.4 (−4.0),
polar T 118.0 (118.4), jet 8.3 m/s at 27° (Isca 10.2 at 10.5°), eddy heat
transport 3.6 PW at 37° (3.0 at 40°). The global-mean T(p) RMS does
**not** close (1.55 K). The offset sits in the lower troposphere: dinosaur
is 2.1–2.7 K cooler below 0.5 bar and within 1 K above. A near-uniform
offset in the convective layer, while the drag-everywhere run was still
taking up +0.05 W/m², pointed to slow deep equilibration. (Corrected 2026-11-11: the offset is steady over 8,000 d; see below.)
A 1,000-d branch cannot settle this: the deep layers equilibrate over
many thousands of days.

**Stage-1 validation configuration (decided 2026-11-10):** drag everywhere +
Isca sponge. Documented misses: the global-mean T(p) offset (1.5 K, −2 to
−2.7 K below 0.5 bar, attributed to slow deep equilibration) and the
latitude of the weak (~10 m/s) 1-bar jets (20° vs 10.5°).

So the big circulation discrepancy in the original configuration comes from
the drag-free equatorial band combined with the missing sponge, not from
anything in dinosaur's core numerics.

## Drag everywhere + sponge extended to 10,000 d (2026-11-11)

| window | KE | 1-bar jet max (lat) | u_eq | polar T | eddy heat transport peak | T(p) global RMS | mean ΔT below 0.5 bar |
|---|---|---|---|---|---|---|---|
| d 1,500–2,000 | 11.2 | 9.4 (20°) | −6.1 | 117.7 | 3.04 PW at 33° | 1.52 K | −2.04 K |
| d 4,500–5,000 | 9.7 | 7.7 (20°) | −5.7 | 117.6 | 3.01 PW at 30° | 1.53 K | −2.05 K |
| d 7,000–8,000 | 9.3 | 7.4 (37°) | −6.0 | 117.6 | 2.93 PW at 27° | 1.53 K | −2.06 K |
| d 9,000–10,000 | **9.0** | 7.4 (36°) | −6.0 | 117.6 | 2.79 PW at 46° | 1.54 K | −2.07 K |
| Isca | **9.4** | 10.2 (10.5°) | −4.0 | 118.4 | 3.03 PW at 40° | — | — |

- **KE now matches** (9.0 vs 9.4, 4 %).
- **Correction:** the deep offset (−2.0 to −2.1 K below 0.5 bar) is constant over 8,000 days. It is a steady model difference, NOT slow deep equilibration as stated above.
- **Cause, from a CPU column test (2026-11-11): κ/c_p.** The column RCE comparison (radiation + convection + fixed diffusion vs Isca's column reference) has the same signature with dinosaur κ: 0 to +0.3 K above 0.5 bar, then −0.6, −1.8, −3.3 and −4.7 K at 0.8, 1.3, 2.0 and 2.8 bar (global-mean RMS 1.52 K). Rerun with Isca κ/R (0.3034 / 3750; `run_column_model_diffusion_fixcheck_iscakappa.py`), the deep bias disappears: RMS 0.52 K, −0.67 K mean below 0.5 bar, a nearly uniform −0.4 to −0.8 K. A lower κ gives a cooler deep adiabat.
- The 3D κ/c_p test (1,000-d branch) still showed −2 to −2.7 K, most likely because 1,000 d is too short for the deep layers to adjust. The fresh 27,000-d run with Isca κ will confirm. The CIN-veto suspect is not needed.
- The 1-bar jets are weak (~7–10 m/s) and their latitude wanders (20° → 36°), so "jet latitude" is not a robust metric in this regime. The same applies to the noisy eddy-transport peak latitude.

## Interpretation for the validation section (Stephen, 2026-11-11)

Without equatorial drag, momentum put into the drag-free equatorial band can
only be removed by the model's numerics: horizontal filters, vertical
diffusion and the time scheme. Those differ between codes, so inter-model
differences get exaggerated. The evidence is that every dissipation term
changed in the drag-free case moved the ±24° jets: sponge, κ/c_p, heat
diffusion and spectral filter (table above). With drag everywhere, a
physical sink dominates and the circulation becomes much less dependent on
the numerics: the two codes then agree to within a few m/s, and on eddy
heat transport to within a few per cent. Validation is therefore done in
the drag-everywhere + sponge configuration. A fresh dinosaur run copying
Isca's exactly (same IC, staging, 27,000 d, averaging window) is in
progress for the final comparison.

**Two checks that rule out set-up mistakes (2026-11-10):**
- *Equatorial drag is configured the same.* dinosaur's 3D runs use
  kf = 1/10 d, sigma_b = 0.85, zero_eq_drag = True with rc = 0.84 (drag off
  within 32.86° of the equator), energy-conserving: the same as Isca's
  reference namelist plus its Fortran defaults (sigma_b = 0.85, rc = 0.84,
  checked in rayleigh_bottom_drag.F90 at the reference commit e95e2132).
  The latitude mask is the same hard step in both codes: drag = kf where
  cos(lat) ≤ rc, else 0, with no smooth taper. Isca's deep-velocity target
  is 0 by default. No run script overrides any of these.
- *Time-step truncation error is not the cause.* Halving dinosaur's dt
  (600 → 300 s) leaves every metric unchanged over 1,000 days (no NaNs).
  This does not test the scheme itself (Isca's leapfrog + Robert–Asselin
  0.03 at dt 1,200 s vs dinosaur's IMEX RK3), only dinosaur's convergence.

Findings along the way: dinosaur's vertical diffusion had a units bug
(fixed; column match with diffusion 15–24 K → 1.4 K); Isca's 3D reference
diffuses momentum (rich_prandtl = 1), dinosaur's 3D filter did not; κ/c_p
differ by ~5 %; dinosaur's top-interface mixing is driven by its own
upper-level shear, not by a height-convention bug.

## What the literature gets

- **Schneider & Liu (2009)**, T213, real Jupiter, the same grey scheme and
  5.7 W m⁻² flux: multiple **off-equatorial jets** from baroclinic
  instability driven by differential radiative heating, plus a
  **prograde (superrotating) equatorial jet** once the intrinsic flux
  exceeds ~2 W m⁻², so that convection reaches the upper troposphere
  (mechanism: Liu & Schneider 2010).
- **Young, Read & Wang (2019)**, Jupiter at 0.7°: spin up a
  **superrotating** equatorial jet through Rossby waves radiating away from
  the equator; whether it develops depends on the level of internal
  heating (as summarised by later papers; not checked against their
  figures).

So in the published real-Jupiter grey-radiation simulations, prograde
off-equatorial jets are expected, as in dinosaur. The equatorial jet is
prograde there, but retrograde in *both* dinosaur and Isca here.

## Is "Isca is the reference" the right framing?

For the **thermal state** and the column physics, yes: the two codes agree
to ~1 K, and every disagreement found was traced to a bug or
setting. For the **jets**, not obviously:
- dinosaur's off-equatorial prograde jets are what the literature gets;
  Isca's near-absence of them in this configuration is the odd one out;
- both models miss the prograde equatorial jet, so the reduced "small
  Jupiter" parameters (or the 3-bar lid) may put this configuration in a
  different regime from Schneider & Liu's;
- no single Isca dissipation term moves dinosaur towards Isca's jets.
  The heat-diffusion and filter tests move it further away.

Suggested reframing for the paper: validate the thermal state and column
physics against Isca (done), and validate the **circulation against
published real-Jupiter simulations** (S&L 2009, Young et al. 2019) and
observations, in the real-Jupiter configuration the paper uses anyway.
Treat the small-Jupiter Isca-vs-dinosaur jet difference as a documented,
unresolved model difference, with the tests above as evidence. Stephen's
call.

Sources: Schneider & Liu 2009, JAS 66:579 (arXiv:0809.4302); Liu &
Schneider 2010, JAS (arXiv:0910.3682); Young, Read & Wang 2019, Icarus
(Part I, jet spin-up in a dry atmosphere).

## Fresh Isca-matched run: Isca's IC at rest blows up in dinosaur (2026-11-11)

Isca's drag_full run starts from col_240_0.0.nc: a zonal-mean T(p, lat) with
a ~50 K equator–pole contrast at the top, u = v = 0. Isca survives it.
dinosaur (drag everywhere + sponge + Isca κ) does not:

| test (first 10 d, 0.5-d output) | day 0.5 | day 1.5 | day 2.5 | NaN by |
|---|---|---|---|---|
| (a) dt 5 min | 115 m/s at σ 0.03, 72° | 95 m/s, T min 64 K | 131 m/s at the pole, T min 26 K | day 3.5 |
| (b) dt 1 min | identical to (a) | identical | identical | day 3.5 |
| (c) dt 5 min + Isca-matched vertical diffusion (Young–Read, heat + momentum, rich_prandtl 1) | 115 m/s | 1,958 m/s, T −44 K | — | day 3 |

- **The failure is independent of dt**, so it is not a CFL or time-step problem.
- Within half a day, winds of ~115 m/s form at the top levels (σ 0.01–0.03) at high latitudes. Polar upper-level temperatures then collapse to unphysical values and the run fails.
- Vertical diffusion makes it worse.
- **Config note:** Isca's drag_full run DOES use vertical diffusion for the whole run (do_diffusivity, free_atm_diff, Young–Read, rich_prandtl = 1). The validated dinosaur config does not.
- The global-mean T(p) start (no meridional gradient) runs stably. That fallback changes the IC, so it is Stephen's call.

**Validation caveat (director, 2026-11-11):** the drag-everywhere match
above compares dinosaur WITHOUT vertical diffusion against Isca WITH it.
Isca's drag_full run has do_diffusivity / Young–Read / rich_prandtl = 1 on
for the whole run.

**Tendency budget of the blow-up** (`heatflux_paper/tendency_by_term.py`,
CPU; polar top = σ < 0.04, |lat| > 70°). The terms are evaluated on the IC
and on the diagA snapshots.

| term | t = 0 | day 0.5 | day 1.5 | day 2.5 |
|---|---|---|---|---|
| dynamics, explicit (K/day, min / max) | 0 | −50 / +85 | −103 / +121 | −181 / +190 |
| dynamics, implicit | 0 | −180 / +114 | −51 / +212 | −367 / −2 (mean −49) |
| radiation | 0 | ≥ −0.02 | ≥ −0.06 | ≥ −0.17 |
| convection, drag | 0 | 0 | 0 | 0 |
| sponge | 0 | ≤ +1.1 | ≤ +0.5 | ≤ +0.6 |
| T filter | ±0.3 | ±0.7 | ±2.5 | ±16 |
| polar-top T range (K) | 86–112 | 81–154 | 64–192 | 26–249 |

At rest, all tendencies vanish. The collapse is produced by the **dynamical
core** (advection + adiabatic terms, in both the explicit and the
semi-implicit parts). No physics term is broken: radiation is negligible at
these tiny optical depths, and the sponge, drag and convection are small.
Adiabatic dynamics conserve θ, so T can never go negative physically. The
negative T is a numerical failure of the dycore at the polar top. It is
independent of dt (dt 5 vs 1 min identical), so it is not a simple CFL
limit. Candidates:
- under-resolved strong vertical motion in the very thin top layers;
- spectral undershoot (Gibbs) at the sharp polar-top T gradient;
- the semi-implicit reference temperature (jgu.initial_state's ref_temps)
  being far from the ~86 K polar top.

Isca survives the same IC: different vertical advection, leapfrog + Robert
filter, and exponential-cutoff damping. A possible dinosaur bug or limitation
for very cold, strongly baroclinic tops. Not resolved.

**Follow-ups (2026-11-11):**
- **Reference temperature of all runs so far:** the semi-implicit reference temperature is isothermal 288 K (the `isothermal_rest_atmosphere` default via `jgu.initial_state`). That is the case for every validation, branch and real-Jupiter run, while the actual T ranges from ~85 to 245 K.
- **Where T first collapses (diagA, CPU):** only on the TOP model level (σ = 0.0062) and only on the pole-most Gaussian rows (±88.9°). It is zonally uniform up to day 2.5. The zonal-mean T on the pole row falls 86 → 47 → 27 → −9 K at days 0, 2, 2.5 and 3, while the next row stays at 75–94 K. This is a pole-row, top-level numerical failure.
- **Reference T = IC global-mean profile** (`--ref_t icgm`, 113–234 K): **does NOT fix it, and is worse.** 411 m/s on the pole row by day 0.5, T min 2 K by day 2.5, NaN by day 3. So the 288 K reference is not the cause of this blow-up.
- **Open:** why dinosaur's pole rows fail for a strongly baroclinic polar top at rest while Isca's don't. Candidates:
  - the pole-row treatment in the spectral transforms (u, v from vorticity/divergence divided by cos(lat) at ±88.9°);
  - the T85 truncation of a field with a sharp polar gradient;
  - Isca's damping, which acts more strongly at high wavenumber.

## Blow-up investigation (Stephen's CFL hypothesis; 2026-11-12, ~0.4 GPU-h)

- **dt really differs.** The logs show dt = 5 and 1 min; `inner_steps = save_every/dt`. The runs are not identical but converged in time: max|u_A − u_B| is 0.1–0.9 m/s up to day 2.5.
- **Not CFL.** At the T85 top level with 1.5-h output, the pole-row T falls *smoothly* (85 → 75 → 49 → 3 K at days 0, 1, 2, 2.9; about −28 K/day). Meanwhile the pole-row |u| stays at 15–40 m/s and the spectral CFL (|u|max·dt·N/a) at ~0.1. The pole-row grid CFL reaches ~1 only at day 2.7, after T is already near 14 K. The wind explosion (164 m/s, day 3.25) follows the T collapse; it doesn't cause it.
- **Pole-row budget (top level, ±88.9°):** radiation, convection, drag and sponge heating all ≈ 0; T filter +1 to +6 K/day. The dynamics swing ±100 K/day between snapshots with a net cooling.
- **Resolution:** T42 survives 4 d (pole row 40 K at day 4), T85 is NaN at ~3.4 d, T170 at ~1.8 d. Faster at higher resolution, where the pole row is closer to the pole.
- **Isca's exponential-cutoff filter:** does not fix it (NaN by day 3.25).
- **SPONGE OFF:** the pole-row top T stays at 83–86 K for 4 days with no cooling. **The collapse needs the sponge.** dinosaur's sponge matches Isca's damping_driver (same levels via nlev_rayfric = the level nearest 2·sponge_pbottom; same profile, 0.5 d, damping to zero, energy-conserving heating). So it is the *dycore's response* to the sponge-driven polar circulation at the top level, not the sponge code.
- **The same signature persists in the validated equilibrium runs** (drag everywhere + sponge, 10k d). At high latitudes the top level (σ 0.0062, ~0.02 bar) is too cold and the level below too warm. At 85–89°: dinosaur 113 / 137 / 114 K vs Isca 132 / 126 / 119 K (top three levels). At 0–30° they agree within a few K. The poleward-most rows show no row-to-row anomaly (≤ 0.2 K), so this is not a pole-row artefact in equilibrium: it is a ~19 K top-level polar cold bias inside the sponge. The earlier "polar T, p < 0.1 bar" metric averaged it away.
- **Status:** mechanism not identified. The likely place is dinosaur's top-level vertical discretisation (vertical advection / energy conversion at σ_top = 0) under strong sponge-driven polar ascent; Isca uses a different vertical scheme. It does not affect the troposphere or the paper's ≥ 0.1 bar diagnostics directly, but it should be documented and ideally fixed.

## Top-level polar cold bias: cause (2026-11-12, CPU only)

- **Time-mean budget, equilibrium drag everywhere + sponge** (`toplevel_budget.py`, days 9,510–10,000, 50 snapshots): at the top three levels, at every latitude, all terms are ≈ 0 to within 0.02 K/day. That covers adiabatic κTω/p, vertical advection, horizontal advection, radiation and convection, and σ̇ ~ 10⁻⁸. The sponge has stopped the flow there and radiation is negligible at these optical depths. Nothing actively *drives* the polar top level to 113 K: it is essentially unforced and stays near its history (the IC's top-level global mean is 113 K).
- **Simmons & Burridge top level:** dinosaur does not use SB81 half-level α (ln 2 at the top). It uses Durran §8.6.5, eq. 8.124, on arithmetic-mean σ centres, with α_j = ½·ln(σc_{j+1}/σc_j) and ω/p[0] = v·∇ln p_s − α₀G₀. This is non-singular and internally consistent (hydrostatic and ω/p use the same α). It differs from Isca's SB81 discretisation, but with ω ≈ 0 in the time mean it cannot produce the equilibrium bias.
- **Vertical heat diffusion is what sets Isca's smooth top.** Top-three-level T (0° / 60° / 85°) in the earlier 1,000-d branches:

  | case | 0° | 60° | 85° |
  |---|---|---|---|
  | sponge, no vdiff | 135/116/120 | 127/124/120 | 118/132/118 (zigzag) |
  | sponge + momentum-only vdiff | 135/117/120 | 127/123/120 | 119/130/120 (zigzag) |
  | sponge + heat-only vdiff | 137/161/159 | 140/157/156 | 139/155/157 (smooth, +30 K too warm) |
  | Isca drag_full (with vdiff) | 132/121/118 | 132/124/119 | 132/126/119 |

  So the top-level zigzag in dinosaur's no-vdiff runs is the *missing vertical heat mixing* that Isca's run has. dinosaur's heat vdiff removes the zigzag but overshoots by ~30 K at levels 1–2. That is the previously noted top-interface diffusivity problem (K at the top interface 47–145 m²/s vs Isca's 0), measured in the drag-free, high-shear state.
- **The start-up collapse from Isca's IC is a separate, transient problem:** sponge-driven adjustment in the first days, converged in dt. It does not arise from the global-mean start.

## OPEN DYCORE ITEM: the Isca-IC start-up collapse (2026-11-12)

Correction to the wording above: I first said the equilibrium top-level bias
had the "same signature" as the start-up collapse. They are separate.
- The equilibrium bias is the missing vertical heat diffusion: the top level is unforced in equilibrium.
- The start-up collapse remains **unexplained**. Isca, in its matching configuration including vertical diffusion, survives the same IC, while dinosaur with vertical diffusion fails faster.

**Best hypothesis (CPU test, `theta_consistency.py`):** dinosaur's T-equation vertical terms are not θ-conserving at the top two levels of this grid, so sponge-driven polar ascent produces spurious heating and cooling there.
- The test compares, at the pole rows, the T-form "κTω/p (Durran 8.124) + centred σ̇ ∂T/∂σ" with the θ-form "(T/θ)(−σ̇ ∂θ/∂σ) + κT v·∇ln p_s" evaluated with the same σ̇.
- On the diagE snapshots they differ by 5–20 K/day at level 0 and **up to ±290 K/day at level 1** (pole row, day 1).
- A few rows equatorward (~82°) and lower down they agree to within a few K/day, apart from one −34 K/day case at level 1 on day 2.
- The grid is strongly non-uniform exactly there. The uneven_sigma top layer (σ 0–0.0124) is **8.4× thicker** than the next (σ 0.0124–0.0139). The arithmetic centres jump from a spacing of 0.0070 to 0.0016.
- Centred differences and Durran's α on such a jump are inconsistent with each other. Isca uses the same half levels, but SB81 log-pressure full levels and its own vertical advection, which plausibly handle the jump better.
- The level-0/level-1 zigzag in equilibrium (113/137 K) fits the same pattern in weaker form.

Caveats:
- The θ-form check uses the same centred vertical advection and ignores horizontal p_s variation, so it is indicative, not exact.
- It does not explain the resolution dependence by itself.

Possible tests, none run (code changes, Stephen's call):
(a) the same IC on a grid without the thick top layer, e.g. a uniform-in-log-σ top or an extra level splitting the top layer;
(b) an energy/θ-consistent top-level treatment, SB81-style α₁ = ln 2 with log-mean full levels, in dinosaur's sigma core.

## Vertical-diffusion test in the drag-everywhere state: FAILED (2026-11-12)

Branch from the 10k drag-everywhere + sponge state with Isca κ and Isca-matched vertical diffusion (Young–Read, heat + momentum, rich_prandtl 1), dt 10 min:

| run | outcome |
|---|---|
| heat + momentum | 155 m/s at the pole row (88.9°), level 24 (mid-troposphere) by day 10; NaN by day 40 |
| heat only | 200 m/s at the pole row, level 24, by day 10; 605 m/s by day 20; NaN by day 30 |
| momentum only | stable for 60 d (max \|u\| 16–18 m/s at the equator) |

- **dinosaur's vertical HEAT diffusion is unstable in this state.** The failure is again a pole-row one. The same scheme ran stably for 500–1,000 d in the drag-free, high-shear branches.
- Plausible mechanism, untested: with weak shear the Young–Read Richardson number is ill-conditioned, and in neutral or unstable columns K takes its maximum dz²/(3τ). That gives grid-point-scale heat-tendency structure the spectral transform resolves worst at the pole rows.
- Isca runs the same scheme stably, so this is a second dinosaur-specific issue, alongside the Isca-IC start-up collapse.
- Consequence: the top-level zigzag cannot simply be fixed by switching on Isca-matched vertical diffusion. dinosaur's heat vdiff needs fixing first.

## Decision and long validation run (2026-11-12)

- Stephen's check on (B): dinosaur's vertical diffusion is **already implicit**. It is a backward-Euler tridiagonal (Thomas) solve applied as an operator-split step filter, as in Isca's vert_diff_mod. So explicit stepping does not explain the heat-vdiff instability, which stays open.
- **(A) taken.** Long validation run WITHOUT vertical diffusion, from the global-mean T(p) start (113–234 K, at rest). Config: drag everywhere + Isca sponge + Isca κ/R. Isca's staging: dt 5 min for 540 d, then dt 10 min to 27,000 d. Compare over days 25,200–27,000. Started 2026-11-12; stable through day 120.
- Documented known differences:
  1. the top-level polar zigzag inside the sponge (113/137 K vs Isca's 132/126 K at 85°), caused by the missing vertical heat mixing;
  2. OPEN: the Isca-IC start-up collapse (θ-inconsistent top levels on the 8.4×-thick top layer);
  3. OPEN: dinosaur's vertical heat diffusion is unstable at the pole row in the weak-shear drag-everywhere state.
- Scheduled for next week as a dycore task: (C), the thick top layer / SB81-consistent top. It may fix 1 and 2, and the vdiff instability is to be re-tested after it.

## VALIDATION RESULT: fresh 27,000-d run vs Isca drag_full (2026-11-13)

Run: `smallJ_t85_validated_gmIC_del_flux_0`. Config: drag everywhere + Isca sponge + Isca κ/R, no vertical diffusion. Start: global-mean T(p) at rest. Isca staging: dt 5 min to 540 d, then dt 10 min to 27,000 d. Comparison window: days 25,200–27,000 (Isca runs 141–150). No NaNs. KE has been level since ~day 9,000.

| quantity | dinosaur | Isca |
|---|---|---|
| global-mean T(p) RMS difference | **0.57 K** (mean below 0.5 bar −0.15 K) | — |
| zonal-mean T RMS below the sponge | **0.57 K** (max 2.4 K) | — |
| KE (J/kg) | **9.1** | 9.4 |
| u_eq at 1 bar | −5.1 | −4.0 |
| 1-bar u at 30° | 4.7 | 7.4 |
| polar T, p < 0.1 bar | 117.3 | 118.4 |
| eddy heat transport peak (vT) | 2.87 PW at 37° | 3.03 PW at 40° |
| top three levels at 85° | 111 / 139 / 112 | 132 / 126 / 119 (known zigzag, inside the sponge) |

AHT (`aht_dinosaur.py`, same window):
- direct 4.02 PW at 37° vs TOA-implied 3.91 PW at 38.5°, RMS residual 0.15 PW, max 0.37 PW;
- TE 3.22 PW at 37–40°, MMC 1.21 PW at 47–50°, SE ≤ 0.03 PW;
- global TOA net −5.52 W/m² (+0.18 W/m² column heating, storage 0.00).

**Conclusion:** with drag everywhere + sponge and Isca's κ, dinosaur reproduces Isca's thermal structure to 0.6 K RMS (the old ~2 K deep bias was κ/c_p) and its circulation and eddy heat transport to within a few per cent. The remaining differences are the top-level polar zigzag inside the sponge and two open dycore items (above), none of which affects the ≥ 0.1 bar diagnostics.

> **CORRECTION 2026-11-19 (sb81_revalidation.md):** The "KE 9.1 vs Isca 9.4" in the validation table above compares dinosaur 10-d SNAPSHOTS with Isca 90-d MEANS. Like-for-like (KE of the 1,800-d time-mean flow), dinosaur is 6.47 vs Isca 8.09 (−20 %). The 1-bar jet latitudes also differ (dinosaur 26/47/69°, Isca 11/30/51/69°).
