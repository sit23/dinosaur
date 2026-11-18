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
