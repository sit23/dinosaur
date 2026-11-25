# Like-for-like checklist (S7): dinosaur vs Isca drag_full, SB81 revalidation + attribution tests (filled 2026-11-19)
- **Variable definition:** u, v (m/s) on model levels. KE metrics: (i) total KE = time-mean of 0.5(u²+v²): Isca from ucomp_sq/vcomp_sq (accumulated every step, continuation runs 151–160) or 10-d snapshots, dinosaur from 10-d snapshots. VERIFIED equal for Isca (18.94 = 18.94). (ii) KE of the time-mean flow, 0.5(ū²+v̄²). (iii) eddy KE = (i) − (ii). Always state which one. T = zonal-mean temperature (K). Eddy vT: Isca vcomp_temp is accumulated EVERY step (so it includes all eddies; verified = 10-d snapshot covariance), dinosaur from snapshot covariance. Like for like.
- **Units:** SI throughout. Heat transport cp: both codes use Isca's κ/R (0.3034 / 3,750, so cp = 12,360 J/kg/K). CORRECTED 2026-11-25 (review): compare_dragfull.py / compare_sb81_revalidation.py had used 13,000 for dino, overstating dino eddy vT transport by 5.2 %. The quoted dino vT peaks scale by 0.951 (e.g. 2.85 → 2.71, 3.01 → 2.86, 2.46 → 2.34 PW). The sweep/AHT scripts (sweep_analysis, aht_clipfalse, …) already used 12,360.
- **Levels:** the same 40 SB81 sigma levels (uneven_sigma, 3 bar), compared BY INDEX. The sigma-core runs use log-mean/midpoint full-level definitions differing only at level 1 (σ 0.0062 vs 0.0046). The "1 bar" row is the level nearest 1e5 Pa in Isca pfull.
- **Mask/domain:** global; cos-lat weights on each model's own Gaussian grid. Both are T85 with 128 lats, the same grid. Level mean unweighted by mass (same for both).
- **Period:** last 1,800 d. Isca = runs 141–150 (days 25,200–27,000). dinosaur from-scratch runs = their days 25,200–27,000. Branch runs (KHEXT, NOKH, KHU) = the last 1,800 d of a 6,000-d branch. fix-only _br = the last 1,000 d of a 2,000-d branch (shorter window, not equilibrated). Branch histories differ from Isca's from-scratch path: stated in every row.
- **Sampling:** Isca 90-d means (18 samples); dinosaur 10-d snapshots (180), averaged first, then KE taken. Time-mean then square for both.
- **Climatology base:** n/a (free-running equilibrium, no anomalies).
- **CMIP6 historical vs amip:** n/a (idealised models).
- **Distributional metrics:** single runs; KE drift over the last 1,000 d is reported per run (equilibration). Run-to-run GPU nondeterminism (~2e-4 vorticity after 20 d) is not quantified as spread; ±1.5 J/kg snapshot-KE fluctuations are the noise scale.
- **Physics config mismatch (found 2026-11-21): Isca drag_full has free-atmosphere Young–Read VERTICAL DIFFUSION (diff_m ~570 m²/s at 1 bar); dinosaur validated/hybrid runs have NONE.** Every dino–Isca comparison so far carries this difference.
- **Members:** one run per config (no ensemble). Every claim is single-member.
- **Regridding vs differencing:** no regridding (identical grid and levels); differences taken directly.

- **Added 2026-11-25:**
  - High-wavenumber filter: Isca drag_full uses an exponential cutoff (n > 60, 2 h); dino can't run it (Test 3 blew up). The only like-for-like grey target is Isca with resolution-dependent ∇⁸ (I-∇⁸ run), which roughly halves Isca's eddy KE (0.40×). Every validation statement must name the filter used in BOTH codes.
  - Time step: Isca drag_full 1,200 s vs dino 600 s.
