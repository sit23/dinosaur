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
