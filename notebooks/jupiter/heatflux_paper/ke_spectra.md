# Global KE spectra and spectral fluxes vs Young & Read 2017 (2026-11-18)
- Script: ke_spectra.py. It follows Y&R eqs 2–5: E_n from ζ, δ; transfer of the non-divergent flow, −∇·(ζ v_ψ); Π_E and Π_Z, total and eddy–eddy.
- Normalisation: Σ E_n = Gauss-weighted global-mean KE.
- Closure check: Π_E at the truncation = 3e-13 vs a peak of 4e-6 W/kg.
- Level 27 (0.74 bar, about the cloud-tracking level). Fix+keheat branches, days 1,010–1,950 (10 snapshots). Positive flux = downscale.
- **Scale conversion:** the model is a "small Jupiter" (a = 25,559 km = R_J/2.74, Ω = 0.58 Ω_J), so compare in physical length L = 2πa/n, not in n.

| del_flux | KE (eddy) m²/s² | eddy slope n 20–40 / 40–70 | Π_E at n = 20 / 30 (W/kg) | Π_E at n = 50 / 70 | sign change (inverse → forward) |
|---|---|---|---|---|---|
| −8 | 20.9 (2.4) | −0.78 / −2.07 | +9e-8 / −5e-8 | +1.6e-7 / −3e-8 | none (no organised cascade) |
| 0 | 19.2 (6.1) | −0.40 / −1.23 | −3.8e-6 / −3.7e-6 | +7e-8 / +1.8e-6 | n ≈ 50 (L ≈ 3,200 km) |
| +4 | 60.1 (10.4) | −0.79 / −2.16 | −1.2e-5 / −9.2e-6 | +1.5e-6 / +3.9e-6 | n ≈ 45–50 |
| +8 | 113 (15.3) | −0.56 / −3.26 | −1.7e-5 / −1.1e-5 | +3.6e-6 / +3.9e-6 | n ≈ 45–50 |

Filter sensitivity at 0 (edgetest runs, 300 d):

| filter | eddy slope 20–40 / 40–70 | Π_E n = 20 / 30 | Π_E n = 50 / 70 |
|---|---|---|---|
| ctl del⁴ 12 h | −0.54 / −1.08 | −3.9e-6 / −3.8e-6 | +3e-8 / +1.8e-6 |
| vf del⁸ 3 h | −1.19 / −2.43 | −3.4e-6 / −3.2e-6 | +8e-7 / +1.0e-6 |
| ec edge cutoff | +0.08 / −1.46 | −2.6e-6 / −2.5e-6 | +3.6e-7 / +1.0e-6 |

## Comparison with Y&R 2017 (Cassini, cloud level)
- **Same two-way cascade:** inverse (upscale) at large scales, forward (downscale) below a crossover scale.
  - Y&R put the crossover at the deformation radius; here it is n ≈ 45–50 for 0/+4/+8.
  - The crossover position is robust to the filter: the sign change lies between n = 40 and 50 for all three filters.
- **Magnitude:** inverse flux ~1e-5 W/kg at +4/+8 and 4e-6 at 0. Y&R's flux is of order 1e-5 W/kg (ε ≈ 0.5–1e-5 from the spectrum). Same order of magnitude.
- **Eddy spectrum:** flat at n ≈ 20–40 as in Y&R, then steepening.
  - The high-n slope (−1.1 to −3.3) is FILTER-CONTROLLED: −1.1/−2.4/−1.5 for the three filters at 0.
  - It also lies within 2× of the truncation, so Y&R's −5/3 can't be tested at T85.
- **−8 has no cascade structure:** weak eddies, and the edge mode dominates small scales.
- **Caveats:**
  - Y&R used three Jupiter rotations of cloud-tracked winds; this uses 10 model snapshots.
  - The model is a small planet with a reduced Ω, so the crossover should be compared with the model's own L_D (to compute: N²-based L_D at 0.74 bar).
  - The forward-cascade range is in the filter-affected band.
- **Needs:** T170 (+8 at T170 never ran) to move the forward-cascade range away from the filter, and a model L_D estimate.
- Polar spectra (Siegelman 2022): coordinating with worker-jpoles. Shared estimator on a polar-stereographic grid is proposed.

## Polar spectra (Siegelman et al. 2022 estimator), first model results
- Script: polar_spectra.py, shared with worker-jpoles, which runs it on the Juno grids.
- **Method follows THEIR CODE** (moist_convection.py l.190–206), not a mirror scheme:
  - u, v are linearly detrended along both axes, Butterworth low-passed (order 1, 250 km), FFT of the box itself (no window), azimuthal binning.
  - The KE flux comes from the same filtered fields.
  - Mirroring is only their path for vorticity/divergence. With scalar mirroring the advective transfer is identically zero, so Π can't come from mirrored fields.
- **Estimator properties (synthetic tests):**
  - True k⁻⁴ᐟ³ reads −1.28. True k⁻³ reads −2.41, because edge leakage biases steep spectra towards −2.
  - Σ T ≠ 0 in a non-periodic box.
  - Both apply equally to model and observations.
- Model: u, v at ~1 bar (clip=False), rotated to map-frame components, on an orthographic box 14,000 × 14,000 km at 100 km centred on the N pole (poleward of ~67° on the small planet). 10 snapshots at 10-d spacing.

| run | box KE (m²/s²) | slope 2,000–7,000 km | slope 1,250–2,500 km | Π at L = 7,000/5,000/2,500/1,500 km (W/kg) |
|---|---|---|---|---|
| T85 −8 | 0.20 | −0.41 | −5.5 | ~1e-10 to 6e-9 (noise) |
| T85 0 | 0.72 | −2.12 | −6.0 | −1e-8 / +3e-9 / +2e-8 / +2e-8 |
| T85 +4 | 0.51 | −1.99 | −4.6 | −1e-8 / −2e-8 / −2e-8 / −2e-8 |
| T85 +8 | 1.25 | −1.99 | −4.3 | −2e-8 / −5e-8 / +3e-9 / +1e-8 |
| T170 −8 | 0.97 | −0.15 | −1.36 | ~±1e-8 |

- **Main point: the model's polar region is far too quiet.**
  - Box KE is 0.2–1.3 m²/s², against Juno polar winds of tens of m/s (hundreds of m²/s²). Polar fluxes are ~1e-8 W/kg, against ~1e-6 globally.
  - At T85 the polar scales below ~2,500 km fall in the resolution/filter cut-off (steep −4 to −6).
  - Siegelman's k⁻⁴ᐟ³ range (100–1,600 km) is unresolved. Only their k⁻³ range (> 1,600 km) is comparable. The model's −2 there is consistent with a steeper true slope, given the estimator bias.
- Implication for the paper: polar cyclones and Juno-like polar turbulence need much more polar energy input (moist convection, which isn't in this dry model, per Siegelman) and resolution. Worth stating as a model limitation, or as a reason for a convective-forcing experiment.

## Juno comparison (worker-jpoles ran polar_spectra.py 'obs' on the Juno grids, 2026-11-18)
- Juno spectra are in ~/project_specific_codes/dowling_ingersoll_poles/.claude/worktrees/jpoles-analysis/data/derived/polar_spectra/.
- **juno_n0103_siegelmangrid:** Siegelman's own 30-km grid, largest NaN-free box 4,230 × 1,290 km. Valid below ~650 km. Slope over 300–1,600 km is −0.98, consistent with the published k⁻⁴ᐟ³ given the estimator calibration.
- **jpoles regrids n0103 and n0204** (45-km Gaussian smoothing; boxes 4,920 × 4,080 and 2,280 × 3,900 km): steeper below ~300 km because of the smoothing.
- **Amplitude gap:** after detrending, Juno box KE is 20–90 m²/s² against 0.2–1.3 in the model. At 1,000–2,000 km, E(k) differs by ~2 orders of magnitude (fig. c). This is now measured with the same estimator. Box sizes and latitude coverage still differ.
- **The k⁻³ range above 1,600 km is NOT constrained by these files.** Siegelman's >7,000 × 20,000 km gap-filled arrays aren't in the supplement.
- **Polar fluxes are not usable for model or Juno:**
  - The non-periodic boxes leave a boundary residual Σ T that is comparable to or larger than max|Π| (model 1e-8–2.5e-7 vs ≤7e-8; Siegelman-grid box −6e-3 vs 6e-3).
  - jpoles' larger regrid boxes close better (Σ T 4e-5, 6e-7) and give mostly upscale Π ~1e-5–1e-4 W/kg at 500–3,000 km.

**fig_ke_spectra.png** (make_fig_ke_spectra.py):
- (a) Global eddy KE spectrum and (b) KE spectral flux vs wavelength 2πa/n at 0.74 bar, for del_flux 0/+4/+8 (fix+keheat, days 1,010–1,950). Marked: Young & Read 2017's jet scale (n = 25 on Jupiter), n⁻⁵ᐟ³ slope and ~1e-5 W/kg flux magnitude. Grey band: the filter-affected n ≥ 64.
- (c) North-polar KE spectrum at ~1 bar from the shared Siegelman-style estimator (detrend, Butterworth 250 km, no window), model vs Juno JIRAM (PJ4) winds. Dashed lines: Siegelman et al. 2022 slopes (arbitrary offset) and their 1,600 km break. Grey band: unresolved at T85. Model box 14,000 km square, Juno boxes 1,300–4,900 km, each trimmed to below half its shorter side.
