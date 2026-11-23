# Audit of the summer (Aug–Sep 2026) Lian & Showman dinosaur-vs-Isca comparison (2026-11-23, read-only)
Source: build_results_log.py / results_log.ipynb (jupiter-gpu), Isca scripts ~/Isca/exp/test_cases/held_suarez/lian_showman_jupiter_*.py (untracked), the L&S forcing in an uncommitted hs_forcing.F90 diff (branch mars_dust_lh; stored in each run's git_hash_used.txt).

## Averaging order (the key issue)
- Isca L&S output: 10-day (or daily) TIME MEANS of ucomp, vcomp, temp, vor, div, teq. NO second moments (no ucomp_sq, vcomp_sq, ucomp_vcomp). The exception is t85_1000day_snapshot30 (days 1001–1030, daily instantaneous).
- dinosaur: instantaneous snapshots every 10 d (T85) or every 50 d (T170, 20 samples in 1,000 d).
- The Isca "KE proxy" (build_results_log.py ~1638, 2444, 2573, 2789) is the KE of 10-d-mean fields, so mean-flow KE (and unweighted). It was never compared numerically with dinosaur's total KE.
- Eddy-KE fractions: one time level each (Isca a 10-d mean, dino a snapshot), unweighted sums over lat and level on different vertical grids. NOT like for like.
- Eddy momentum flux/acceleration: Isca from ~10 ten-day means (days ~200–300), dino from 3 snapshots (modes B/C); mode A's dino value came from days 800–1000 against Isca's 200–300. NOT like for like.
## What still stands / what is at risk
- STANDS (linear quantities): zonal-mean u and T comparisons (e.g. mode B equatorial jet 12.6 vs 10.8 m/s; deep westward flow −17.6 vs −22.3); speed numbers; T85 near-laminar in both (checked with snapshot30).
- AT RISK / unverified: all eddy-KE fractions and eddy-acceleration ratios. The mode A text "~2×" contradicts its printed ~2,000×. Mode C's "Isca laminar, real disagreement" rests on time-mean Isca fields only. The mode B eddy fraction (dino 0.018–0.043 vs Isca 0.090 from a 10-d mean, likely biased low) already points to a dinosaur eddy deficit, as in grey radiation.
