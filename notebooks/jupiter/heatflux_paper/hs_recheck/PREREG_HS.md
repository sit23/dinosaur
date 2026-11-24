# Pre-registration: Held–Suarez (1994) dinosaur-vs-Isca KE check (D52 fallback after L&S was inconclusive for eddies; 2026-11-24)
## Why
In L&S mode B T85 the eddies are ~1 % of KE and their 250-d-window ratios vary by ×2, so eddy KE couldn't discriminate (RESULT_LS.md). In standard Earth HS the transient eddies are a large, well-sampled fraction of KE, so it's a clean dycore + high-wavenumber-filter test.
## Members (single runs)
- Isca: standard HS test case (held_suarez_test_case.py), T42, 25 levels uneven_sigma (scale_heights 6, exponent 7.5, surf_res 0.5), dt 600 s, damping_order 4 (∇⁸, resolution_dependent, coeff 1.157e-4 s⁻¹), energy fixer on (default).
  - CHANGE vs the test case: hs_forcing do_conserve_energy = .false., to match dinosaur's HS forcing (which returns no frictional heat); stated as a like-for-like choice.
  - From rest, 1,200 d. Isca build: the same worktree/executable as the L&S recheck (DryCodeBase, held_suarez.x).
- dinosaur, same 25 levels (bk from the Isca output), T42 (64 × 128), dt 10 min, Earth constants passed explicitly (R 6,371 km, Ω 7.292115e-5, g 9.80, R_d 287.04, κ 2/7), standard HS forcing, p0 1e5 Pa, option A + t00_offset:
  - H1: hybrid core, paper per-field high-wavenumber filter;
  - H3: hybrid core, Isca-matched all-field ∇⁸ (τ = 2.4 h × (42·43/(43·44))⁴ at dino's padding normalisation).
  - (H2 sigma core omitted: the core had no effect in L&S.)
## Outputs
Isca: 30-d means of u, v, T + ucomp_sq, vcomp_sq, ucomp_vcomp, vcomp_temp (every step) + 5-d instantaneous ps, u, v, T. dino: 5-d snapshots.
## Window and metrics
Days 200–1,200 (1,000 d, 200 snapshots). Averaging order as GR-12: total KE = time-mean of u²; mean-flow KE = KE of the time-mean flow; eddy = difference. Report lvl and mass (dσ) weighting, both cos-lat. Also: eddy KE in two 500-d halves, zonal-deviation KE, [ū] jet maxima and latitude, eddy momentum flux [u'v'] peak, transient EKE at ~250 hPa by zonal-wavenumber band. Isca oracle: 5-d snapshot total vs every-step u² within 2 %.
## Criteria (decided now)
- MATCH: eddy KE within ±20 % of Isca's (both weightings), in BOTH halves, and mean-flow KE within ±20 %.
- DEFICIT: eddy KE < 0.7 × Isca in both halves.
- Otherwise: partial/inconclusive. If the halves differ by > 20 % in Isca itself, the window is too noisy: report that and extend.
- Expected from HS literature: eddy KE is a large fraction of the total (order 30–60 %). If Isca's eddy fraction is < 10 %, flag the setup.
