# SB81 hybrid-core revalidation vs Isca drag_full (2026-11-19)

Run: smallJ_t85_validated_keheat_t00off_sb81_gmIC_del_flux_0 (greyrad-sb81 b0fb332; --core hybrid --ic gm --t00_offset --keheat;
540 d spin-up at dt 5 min, then dt 10 min to day 27,000; 13.8 GPU-h on the A40). Window: the last 1,800 d (days 25,200-27,000 vs Isca runs 141-150).
Script: heatflux_paper/compare_sb81_revalidation.py (vT peak uses each model's own cp; same method for all rows).

| run | KE (J/kg) | u_eq 1 bar | u 30° 1 bar | T_pol p<0.1 bar | vT peak (PW@lat) | T_gm RMS | T_zm RMS below sponge | max abs dT | top 3 at 85N |
|---|---|---|---|---|---|---|---|---|---|
| dino SB81 (hybrid+keheat+t00off) | **15.7** | **−10.0** | 7.0 | 118.6 | 2.85@38.5 | 0.45 | 0.61 | 2.1 | **131/126/119** |
| dino sigma (13 Nov, no keheat/t00off) | 9.1 | −5.1 | 4.7 | 117.3 | 3.01@37.1 | 0.57 | 0.57 | 2.4 | 111/139/112 |
| Isca drag_full | 9.4 | −4.0 | 7.4 | 118.4 | 3.03@39.9 | — | — | — | 132/126/119 |

## Verdict against the pre-set criteria: FAIL (KE), PASS (thermal, top)
- PASS: thermal structure (0.45/0.61 K RMS); the top-level polar zigzag is gone and matches Isca to 1 K; u at 30° improves (7.0 vs 7.4).
- FAIL: KE +67 % and stronger equatorial subrotation (−10 vs −4); vT peak −6 %. KE levels off at 15–17 J/kg from ~day 6,000 (no drift; fluctuations ±1.5, so not GPU nondeterminism).
- The excess is in the ZONAL-MEAN flow at mid-levels: total/zonal-mean-u KE by level (every 4th) is 19/16 32/26 42/31 28/22 for SB81, against 11/9 22/18 20/12 15/10 for sigma.
- Caveat: dinosaur KE comes from 10-d snapshots and Isca's from 3-monthly means. Because the excess is in the zonal-mean part, the averaging can't explain it.

## Attribution (three things changed at once: core, keheat, t00_offset)
- CPU check, sigma-core 2,000-d branches from the sweep end state at del_flux 0: fix-only KE 9.7 → 8.9; fix+keheat 9.7 → 10.9, still rising, and again mostly zonal-mean (mid-level 25/20 vs 22/18). So keheat is a plausible cause.
- GPU test running: sigma + keheat + t00off continued for 6,000 d at dt 10 (greyrad-keheat, heatflux_paper/run_keheat_sigma_ext.sh, run ..._keheat_t00off_del_flux_0_ext, done-file KHEXT.done).
  - KE → 15–16: keheat is the cause and the core is cleared.
  - KE levels off near 10–11: the core is the cause; next, a no-keheat branch from the SB81 end state.
- Implication: if keheat is the cause, the fix+keheat sweep KE/EKE numbers (×5.8, ×14.5) are not equilibrated and are suspect, and the from-scratch sweep config needs rethinking (e.g. Isca-like uniform energy return).
