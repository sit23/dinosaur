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

## UPDATE 2026-11-19 (midday): attribution test 1 + matched KE metric (ke_matched.py)
KHEXT (sigma + keheat + t00off, 6,000 d at dt 10 from the 2,000-d _br branch) settles at a snapshot KE of 12.1 J/kg, flat (+0.4 %/1,000 d). Neither clean outcome: keheat adds ~3 J/kg on the sigma core and the hybrid core adds ~3.5 more (assuming additivity, untested).

**Method correction.** Isca's atmos_3monthly fields are 90-d MEANS (diag_table time-avg .true.; average_DT = 90 d), so its "KE" excludes transient eddy KE, while dinosaur's comes from 10-d snapshots. Matched metric: KE of the time-mean flow over the same 1,800-d window (1,000 d for the 2,000-d _br), cos-weighted, level mean:

| run | KE snapshots | **KE time-mean** | KE of [ū] | u_eq 1 bar | 1-bar jet peaks 0–70N (lat:u) |
|---|---|---|---|---|---|
| Isca drag_full | — | **8.09** | 8.06 | −4.0 | 11:10.2 30:7.4 51:3.2 69:0.5 |
| sigma 13 Nov (no keheat, no t00off) | 9.12 | **6.47** (−20 %) | 6.45 | −5.1 | 26:8.6 47:6.3 69:2.5 |
| sigma fix-only _br (t00off) | 9.15 | **6.49** (−20 %) | 6.47 | −5.4 | 18:6.8 34:7.7 55:4.6 |
| sigma keheat KHEXT | 12.07 | **9.26** (+14 %) | 9.24 | −5.7 | 20:9.6 40:8.4 62:4.8 |
| SB81 keheat | 15.69 | **12.29** (+52 %) | 12.27 | −10.0 | 9:9.2 26:12.3 50:7.9 |

- The 13 Nov "KE 9.1 vs 9.4 match" was a method artefact: like-for-like, the old validated run is 20 % LOW. jet_discrepancy.md's validation table needs this correction.
- The SB81 excess is +52 % (not +67 %).
- Isca sits between sigma+keheat (+14 %) and sigma without energy return (−20 %).
- 1-bar jet LATITUDES: SB81 (9/26/50°) is the closest match to Isca (11/30/51°). The sigma runs' jets sit at 18–26/34–47/55–69°. So SB81 gets the jet positions right but too strong (12.3 vs 7.4 m/s at ~30°).
- Almost all the time-mean KE is in [ū].

## Attribution test 2 (running): hybrid core, NO keheat (t00off), 6,000 d from the SB81 end state
Driver: run_sb81_nokeheat_ext.sh; run ..._t00off_sb81_gmIC_del_flux_0_nokh; done-file SB81NOKH.done. Outcomes, written down before the result (time-mean KE; sigma fix-only = 6.5, Isca = 8.1):
- ≈ 6.5: the core is neutral; local keheat causes the excess and the hybrid core amplifies it. Proposed paper config: Isca-like UNIFORM energy return (Stephen's call).
- ≥ ~9: the core adds KE on its own. Before any sweep, check on CPU the per-level drag and sponge coefficients in both configs and the SB81 physics-level adapter.
- Not flat (> 1 %/1,000 d over the last 1,000 d): extend rather than call it.

## UPDATE 2026-11-19 (afternoon): attribution test 2 — the hybrid core adds KE on its own
SB81NOKH (hybrid, t00off, NO keheat; 6,000 d from the SB81 end state): time-mean KE **10.45** (snapshot 13.9). sigma fix-only gives 6.49 and Isca 8.09. u_eq −10.0; 1-bar jets 9:9.1 27:10.5 54:6.0.
- The KE series is still falling slowly: 16.0 → 13.9 snapshot over 6,000 d, last 1,000 d −1.4 %/1,000 d, so not quite flat. At that rate it would take more than 20,000 d to reach the sigma value, so the verdict doesn't depend on it.
- Pre-set outcome "≥ ~9": **the core adds ~+4 J/kg time-mean KE on its own (+60 % vs sigma)**, and keheat adds ~+2–3 on either core (sigma +2.8, hybrid +1.8).
- The equatorial subrotation (−10 vs −4) is a CORE effect: it's identical with and without keheat.
- CPU wiring audit: no wiring cause.
  - Bottom drag (sigma_b = 0.85) acts on 1 level in both configs, with ramp 0.645 (midpoint) vs 0.642 (SB81).
  - The sponge covers the same 14 levels.
  - Full levels differ only at the top level (σ 0.0062 midpoint vs 0.0046 SB81/Isca); levels 2–40 agree to < 0.1 %.
  - So the KE difference comes from the dycore's vertical discretisation itself, not from how the physics is wired.
- Both cores are now off Isca's KE in opposite directions (sigma −20 %, hybrid +29 % without energy return). The hybrid core matches Isca in the jet latitudes and the polar top; the sigma core matches neither.
- Remaining known config difference from Isca: the HORIZONTAL DAMPING. Isca uses exponential_cutoff, n > 60, order 4, 2 h; we use the per-field del⁴ with 12 h at the truncation. filter_sensitivity.md showed this moves KE by −15…+24 %. A second difference is energy return: Isca returns uniformly; we have none (fix) or local (keheat).
- Proposed next test (~3 GPU-h, not launched): hybrid + --isca_filter (Isca's damping), branched from the SB81NOKH end state. If KE drops to ~8, the paper config is hybrid + Isca filter (+ an Isca-like uniform energy return, small code change).

## Test 3 (director-approved 2026-11-19): hybrid + --isca_filter, no keheat, t00off, 6,000 d from the SB81NOKH end state
Pass criteria, set before launch (director), measured over the last 1,800 d with ke_matched.py against Isca drag_full:
- time-mean KE within ±10 % of 8.09 (7.28–8.90);
- 1-bar jet latitudes within 2° of Isca (11/30/51°);
- 1-bar equatorial u within 2 m/s of Isca (−4.0, i.e. −6.0 … −2.0).
Driver: run_sb81_iscafilt_ext.sh; done-file SB81ISCAF.done.

## Test 3 RESULT: numerical blow-up, killed at day 30 (not a KE pass/fail)
With --isca_filter, KE (snapshot) went 14 → 45 → 61 → 81 J/kg at days 10/20/30; max |u| ~100 m/s. The zonal-mean KE was unchanged; the EDDY KE grew ~10× at mid-levels. Cause: Isca's filter damps only n > 60, while our per-field filter also damps DIVERGENCE strongly at every n (del⁴, 2 h at the truncation). In dinosaur's IMEX-RK scheme, without that divergence damping the eddies run away. Isca survives the same filter, probably because of its leapfrog/Robert time scheme's own damping. So Isca's filter is not transferable as-is, and "use Isca's filter" is not an option for the paper config.

## Test 4 (option A, director-approved 2026-11-19): hybrid + per-field filter + UNIFORM energy return (--keheat --keheat_uniform)
New option: ke_conserving_vor_div_step_filter(uniform_dsigma=...) returns the filter KE loss as ONE globally uniform T increment, c = <dKE>_mass/cp. This is Isca's do_energy_correction form, applied to the filter loss only.
- CPU test in float64 (NOKH checkpoint, exaggerated dt/tau): energy residual exactly 0; dT uniform at 1.6e-8 (nondim) at every point.
- In float32 production the per-step c is only a few ulp of the t00-offset carrier: resolved, but with unbiased roundoff noise. Check the global energy budget after the run.
Branched from the SB81NOKH end state, 6,000 d at dt 10. Done-file SB81KHU.done. Criteria, set before the run (time-mean KE via ke_matched.py, last 1,800 d):
- PASS vs Isca: KE 8.09 ±10 % (7.28–8.90); 1-bar jets within 2° (11/30/51°); u_eq within 2 m/s of −4.0.
- keheat-location hypothesis: SUPPORTED if KE(uniform) sits ≥ 1.5 J/kg below hybrid+local keheat (12.29), i.e. ≤ ~10.8, near the no-return 10.45. REJECTED if KE(uniform) ≥ ~11.8 (the same as local).
- Expectation: given NOKH (10.45) and the core's u_eq −10, the Isca PASS is unlikely; the hypothesis test is the main output.

## Test 4 RESULT (finished 13:51 UTC 19 Nov)
| run | KE time-mean | u_eq | 1-bar jets (lat:u) |
|---|---|---|---|
| Isca | 8.09 | −4.0 | 11:10.2 30:7.4 51:3.2 69:0.5 |
| hybrid, no return (NOKH) | 10.45 | −10.0 | 9:9.1 27:10.5 54:6.0 |
| **hybrid, uniform return (KHU)** | **10.47** | **−9.0** | 9:10.7 32:9.8 57:5.6 |
| hybrid, local keheat | 12.29 | −10.0 | 9:9.2 26:12.3 50:7.9 |
- **Isca PASS: NO.** KE +29 % (limit ±10 %); u_eq −9.0 vs −4.0 (limit 2 m/s); jets 9/32/57 vs 11/30/51 (the third jet is 6° off).
- **keheat-location hypothesis: SUPPORTED (provisional).** Uniform return gives the same KE as no return (10.47 vs 10.45), 1.8 J/kg below local keheat (pre-set threshold ≤ 10.8).
- Caveats:
  - KHU is still rising (+1.8 %/1,000 d over the last 1,000 d; the pre-set flatness limit is 1 %).
  - KHU started from the NOKH state, while local keheat ran from scratch.
  - A bracketing test from the other side (uniform return branched from the local-keheat end state; it should fall to ~10.5) would make the result robust: ~3 GPU-h.
  - The float32 energy budget of the uniform return is not yet checked from model output.
- So the hybrid core's own excess (~+2.4 J/kg time-mean, u_eq −9…−10) is what remains vs Isca, with no energy-return choice fixing it.

## KE averaging-order check with the Isca continuation (2026-11-20/21; ke_averaging_check.py, eke_where.py, eke_rot_div.py)
Isca drag_full continued from res0150 for runs 151–160 (days 27,000–28,800) on maths2: the same executable and an IDENTICAL namelist. The diag_table adds ucomp_sq/vcomp_sq (averaged every step) and atmos_10day_inst (instantaneous every 10 d). Script ~/cluster_jobs/isca_dragfull_keext/run_keext.py. dinosaur = the last 1,800 d of each run. KE = 0.5(u²+v²), zonal mean, cos-lat weighted, unweighted level mean (by index), J/kg.

| | total KE (time-mean of u²) | KE of the time-mean flow | eddy KE (difference) |
|---|---|---|---|
| Isca, every-step u² (ucomp_sq) | **18.94** | 7.43 (from 90-d means) | 11.51 |
| Isca, 10-d snapshots | **18.94** | 7.45 (from snapshots) | 11.48 |
| dino hybrid + A (uniform return) | 13.98 | 10.47 | **3.51** |
| dino hybrid, no return | 13.90 | 10.45 | 3.44 |
| dino hybrid, local keheat | 15.69 | 12.29 | 3.40 |
| dino sigma, local keheat | 12.07 | 9.26 | 2.82 |

- **Methods check (Stephen's request): PASS.** For Isca, the snapshot method gives exactly the every-step u² result (18.94 = 18.94, and level by level), and the mean-flow KE from snapshots equals that from the 90-d means (7.45 vs 7.43). So 10-d snapshots are an unbiased total-KE estimate, and the dinosaur snapshot numbers can be compared directly with Isca's ucomp_sq.
- The OLD "Isca KE" (mean of squared 90-d means) is 9.94 here: neither total nor mean-flow KE.
- Isca's own mean-flow KE differs by 8 % between consecutive 1,800-d windows (8.09 for runs 141–150, 7.43 for 151–160): an internal-variability scale.
- **NEW FINDING: dinosaur's eddy KE is ~3–4× too LOW.**
  - Eddy KE: Isca 11.5 vs dinosaur 3.4–3.5, with the hybrid core and every energy-return option.
  - Total KE: 18.9 vs 14.0 (−26 %). Mean-flow KE: 7.4 vs 10.5 (+41 %).
  - At 1 bar the transient EKE is 18.2 vs 4.8, low at every latitude (×2–7) and every zonal-wavenumber band. The biggest gap is at m = 31–60 (×6) and 16–30 (×4); the zonal-mean transients (m = 0) are ×2.5.
  - Most of the deficit is in the ROTATIONAL eddies (Isca 15.0 vs dinosaur ~4.7 J/kg, via a u,v → ζ,δ round trip). That rules out missing gravity waves only. It does NOT rule out the divergence part of the high-wavenumber filter weakening the balanced eddies (via the ageostrophic/ω circulation). The dinosaur round trip misses its total by 16 % (Isca 1 %), so the divergent fractions are not quoted.
  - The eddy heat transport peak is less affected: 3.08 PW at 37° (Isca, every-step v·T) vs 2.46 PW at 44° (dino hybrid+A), −20 %.
- This was hidden before because only the KE of the mean flow (or the mismatched 90-d number) was ever compared.
- Further checks (CPU):
  - Isca eddy v'T' from 10-d snapshots = every-step vcomp_temp (0.10 K m/s at 37°, level mean), so the vT method is validated too.
  - Transient T'² (level and global mean): Isca 0.03 vs dino 0.01 K² (×3, consistent with the EKE deficit). Eddy vT is less affected (level-mean peak 0.10 vs 0.06 K m/s; mass-weighted transport 3.08 vs 2.46 PW).
- Candidate causes (all untested hypotheses; physical interpretation needs Stephen's sign-off):
  1. **Missing free-atmosphere VERTICAL DIFFUSION.** Isca drag_full runs Young–Read diffusion (vert_turb_driver do_diffusivity, free_atm_diff, rich_prandtl = 1). Isca's saved diff_m, global mean: ~50 m²/s at 0.5 bar, ~570 at 1 bar, ~310 at 2 bar (max ~1,000), i.e. layer-mixing times of ~1 d near 1 bar. Every dinosaur run since the validation has NO vertical diffusion. This is a prime candidate for the +41 % mean-flow KE / strong jets, and possibly for the eddies. It was missing from the like-for-like checklist.
  2. **The high-wavenumber filter.** The per-field filter damps vorticity with ∇⁴ (e-folding ~6 d at n ≈ 45) and divergence with ∇² (order 1, corrected 2026-11-21; 2 h at the truncation, ~7 h at n ≈ 45, ~1.5 d at n ≈ 20). Isca's exponential cutoff leaves n ≤ 60 undamped. The existing 300-d filter tests (edgetest, del_flux 0, last 200 d) show a more scale-selective vorticity damping (del⁸ 3 h) raises EKE from 2.65 to 3.48 (+31 %), so it helps but on its own is not ×3.
  3. **Time scheme** (IMEX-RK vs leapfrog/Robert).


## T1 (director-approved 2026-11-21): hybrid + A + Isca-matched Young–Read vertical MOMENTUM diffusion (--vdiff --vdiff_mode momentum, rich_prandtl = 1)
- Code fix first (jupiter_gcm_utils.run_integration_chunked): with --t00_offset, extra filters (vertical diffusion) used to see the OFFSET carrier temperature, giving a wrong Richardson number and K. They now run on unshifted copies and only their increments are added to the carrier. No earlier run combined vdiff with t00_offset, so no past result is affected.
- Momentum only first, because dinosaur's vertical HEAT diffusion was unstable at the pole row before (jet_discrepancy.md). Isca diffuses both; heat is a later step if T1 is stable. CORRECTED 2026-11-21: Isca DOES return the momentum-diffusion dissipation as local heat (vert_diff do_conserve_energy, hard-coded .true. in idealized_moist_phys's vert_diff_init call; dissipative_heat = −(u+½dt·du)du/cp…). dinosaur's vertical_diffusion does NOT, so T1 had a KE→heat leak that Isca doesn't have: another energy mismatch.
- Branched from the hybrid + A (KHU) end state, 6,000 d at dt 10. Done-file SB81T1.done.
- Pre-registered criteria, last 1,800 d, Isca continuation values (ke_averaging_check.py metrics):
  - eddy KE (total snapshot KE − mean-flow KE) toward 11.5 J/kg: IMPROVED if ≥ 5.0 (from 3.5), MATCH if within ±20 % (9.2–13.8);
  - mean-flow KE toward 7.4: IMPROVED if ≤ 9.5 (from 10.5), MATCH if within ±15 % (6.3–8.5);
  - u_eq at 1 bar toward −4.0 (MATCH within 2 m/s);
  - the run must stay stable (no NaN; KE drift < 2 %/1,000 d over the last 1,000 d, otherwise report as not equilibrated);
  - diagnostic: dinosaur's own K_m at ~1 bar vs Isca diff_m (~570 m²/s).

## T1 RESULT (finished 10:43 UTC 21 Nov): FAILS all pre-registered criteria
Last 1,800 d: total KE 17.98, mean-flow 14.24, eddy 3.74 J/kg, u_eq −9.1, jets 9:15.1 37:9.6 61:5.3. Baseline A (KHU): 13.98 / 10.47 / 3.51, −9.0. Isca: 18.94 / 7.43 / 11.51, −4.0.
- Eddy KE 3.74 (criterion ≥ 5.0): not improved. Mean-flow KE 14.24 (criterion ≤ 9.5): moved the WRONG way (+36 %). u_eq: unchanged.
- Snapshot KE is noisy and still rising (+1.1 %/1,000 d; 13.5 → 19.0 → 17.2 over the run).
- This tested vertical MOMENTUM diffusion only, not Isca's heat + momentum Young–Read setup. isca_heights was left at the default (False).
- The eddy deficit did not respond to momentum vertical diffusion.
- NO interpretation yet. Code checks are pending (the _unshifted wrapper is first used here; a mixing oracle; dinosaur K_m vs Isca diff_m; the thermal response). Checked: that line was WRONG (Isca returns the heat; see the T1 section above).

## T2 (director-approved 2026-11-21): hybrid + A, divergence high-wavenumber filter made scale-selective (--div_order 4, i.e. ∇⁸, still 2 h at the truncation); vorticity and temperature parts unchanged; no vertical diffusion
Branched from the KHU end state, 6,000 d at dt 10. Done-file SB81T2.done. Pre-registered criteria (same as T1): eddy KE IMPROVED if ≥ 5.0, MATCH 9.2–13.8; mean-flow KE IMPROVED if ≤ 9.5, MATCH 6.3–8.5; u_eq MATCH within 2 m/s of −4.0; stable; kill if KE runs away as in Test 3 (check the first 3 chunks).

## T1 code checks (CPU, vdiff_checks.py, on the T1 end checkpoint): T1's result is NOT a coding error
1. The t00 wrapper is EXACT: direct-on-true-state vs through-the-carrier differences are 0 for ζ, δ, T and ln ps. Momentum-only mode leaves T bit-identical.
2. Mixing oracle passes: column momentum (Σu dσ) is conserved to 1e-6 relative; column KE decreases (99.6 % of columns; the 0.4 % increases are at truncation-noise level, 2 % of the largest decrease).
3. dinosaur K_m (its own young_read_diffusivity on the T1 end state, snapshot) vs Isca diff_m (time mean):
   - ~0.1 bar: 0 vs ~0;
   - ~0.5 bar: 4 vs ~50 m²/s;
   - ~1 bar: 875 vs ~570 m²/s (mixing at 88 % of points);
   - ~1.9 bar: 123 vs ~310 m²/s.
   The same order of magnitude, with a sharper peak near 1 bar in dinosaur. (isca_heights=False was used; the docstring says it only matters at the top interface, where K = 0 here.)
4. Thermal response: T1 is as close to Isca as A. T_gm RMS 0.43 vs 0.48 K, T_zm RMS below the sponge 0.78 vs 0.81 K, polar top 132/126/119 in both (= Isca). So T1 changed the circulation, not the thermal state.
- Known remaining config gaps for a T1b (NOT launched): Isca also diffuses HEAT and returns the momentum-diffusion dissipation as heat. Heat diffusion under t00_offset needs a precision fix first (the T increment is formed from two full-magnitude float32 fields).
- No mechanism is offered for the mean-flow KE rise (needs Stephen's sign-off).

## T2 RESULT (finished 14:07 UTC 21 Nov): FAILS the pre-registered criteria
Last 1,800 d: total 14.54 / mean-flow 11.46 / eddy 3.08 J/kg, u_eq −11.5, jets 15:8.3 37:8.7 61:4.7. Thermal: T_gm RMS 0.40 K, T_zm RMS below the sponge 0.71 K, polar top 132/126/119 (= Isca).
- Eddy KE 3.08 (≥ 5.0 needed): slightly LOWER than A (3.51). Mean-flow KE 11.46 (≤ 9.5 needed): not improved. u_eq worse (−11.5).
- Not equilibrated: snapshot KE jumped 14 → 17 J/kg in the first 10 d after the switch, then decayed (−2.7 %/1,000 d over the last 1,000 d). No runaway (the guard never fired; max |u| ≤ 41 m/s).
- Summary of T1 + T2: neither momentum vertical diffusion nor a scale-selective divergence high-wavenumber filter raises dinosaur's eddy KE. The deficit (×0.3) is robust to both. Untested: the vorticity part of the high-wavenumber filter (edgetest: del⁸ +31 % EKE), heat vertical diffusion with dissipative heating (the full Isca vdiff, which needs a t00-precision fix first), and the time scheme. No mechanism offered (needs Stephen's sign-off).

## T4 (director-approved 2026-11-24): grey radiation, hybrid + A, all-field ∇⁸ high-wavenumber filter
- Motivation: HS T42 (RESULT_HS.md, GR-18): the all-field ∇⁸ filter reproduces Isca's eddy/mean KE; the paper per-field filter gives eddy 0.78×.
- Filter: vorticity, divergence and temperature all ∇⁸ (order 4) with τ = 2.19 h at the truncation (= Isca's default resolution_dependent coeff 1/2.4 h at n = 85, rescaled to dino's n = 86 normalisation). NB Isca drag_full itself uses an exponential cutoff (n > 60), which blew up in dino (Test 3). So this is "the standard scale-selective ∇⁸", not drag_full's own filter.
- Branched from the KHU (hybrid + A) end state, 6,000 d at dt 10. Done-file SB81T4.done. Stability watch: KE runaway guard (kill if snapshot KE > 40 J/kg), pole-row EKE and n = 82–85 energy share on the first chunks.
- Pre-registered criteria vs the Isca drag_full continuation (GR-12 definitions; last 1,800 d):
  - eddy KE (Isca 11.51 J/kg lvl): MATCH within ±25 % (8.6–14.4), IMPROVED if ≥ 5.0 (A: 3.51);
  - mass-weighted mean-flow KE: MATCH within ±25 % of Isca's (computed with the same script);
  - u_eq at 1 bar within 2 m/s of −4.0;
  - equilibration trend over the last 1,000 d reported (flag > 2 %/1,000 d);
  - thermal state not degraded (T_zm RMS below the sponge ≤ 1.0 K).

## T4 RESULT (finished 09:57 UTC 24 Nov; score_T4.py vs the Isca continuation, last 1,800 d)
| run | total KE (lvl/mass) | mean-flow KE | eddy KE | eddy / Isca | mean-flow / Isca | u_eq 1 bar | T_zm RMS < sponge | trend %/1,000 d |
|---|---|---|---|---|---|---|---|---|
| Isca drag_full | 18.94 / 20.69 | 7.43 / 6.36 | 11.51 / 14.33 | — | — | −4.4 | — | — |
| A (KHU, paper high-wavenumber filter) | 13.98 / 14.66 | 10.47 / 10.48 | 3.51 / 4.18 | 0.31 / 0.29 | 1.41 / 1.65 | −9.0 | 0.81 K | +1.7 |
| **T4 (all-field ∇⁸)** | 20.04 / 23.43 | 12.04 / 12.99 | **8.00 / 10.44** | **0.70 / 0.73** | **1.62 / 2.04** | **−12.3** | 0.56 K | +0.2 |

Pre-registered verdicts:
- Eddy KE: IMPROVED (8.00 ≥ 5.0; more than doubled) but not MATCH (needs 8.6–14.4; 0.70×). Half-window eddy KE / Isca's full-window eddy KE = 0.58 and 0.50; half windows absorb slow variability into the mean, so these are biased low and are not a criterion.
- Mass-weighted mean-flow KE: FAIL (2.04× Isca; worse than A's 1.65×).
- u_eq: FAIL (−12.3 vs −4.4; worse).
- Thermal: improved (0.56 K). Equilibrated (+0.2 %/1,000 d). No instability: KE overshot to ~38 J/kg at day ~200 after the switch, then settled; pole-row EKE ≤ 3 J/kg.

Reading (hypotheses, need Stephen's sign-off):
- The paper high-wavenumber filter explains a large part of the eddy deficit (0.31× → 0.70×), consistent with HS (GR-18).
- What remains: eddies still ~30 % low, and the MEAN flow is now ~2× too strong.
- The obvious remaining like-for-like gap is Isca's free-atmosphere Young–Read vertical diffusion: heat + momentum, with K_m ~570 m²/s at 1 bar, and the momentum dissipation returned as heat. dinosaur still lacks it. The momentum-only test (T1) was run with the OLD filter.
- Proposed T5 (needs approval + code): T4 + full Isca vertical diffusion (heat + momentum + dissipative heating). Needs a float32-precision fix for heat-diffusion increments under t00_offset and a dissipative-heating term (~0.5–1 d code + CPU tests), then ~4 GPU-h.

## I-∇⁸ (reviewer round 1 + director-approved 2026-11-25): does Isca's OWN KE partition depend on its high-wavenumber filter?
- Isca drag_full continued from res0150 with damping_option = resolution_dependent, order 4 (∇⁸), coeff 1.157e-4 s⁻¹ (Isca's default; the same filter as dino T4). Everything else identical to the keext continuation (the same executable, namelist and diagnostics incl. ucomp_sq/vcomp_sq + 10-d snapshots).
- 20 runs (3,600 d) on maths-hosts; analyse the LAST 1,800 d (days 30,600–32,400 of model time). ~cluster_jobs/isca_dragfull_del8/.
- Pre-registered reading (metrics as GR-12, lvl and mass):
  - "TARGET STABLE": Isca-∇⁸ eddy KE and mass-weighted mean-flow KE within ±15 % of Isca-cutoff (11.51 / 6.36). Then the T4 comparison stands as is.
  - "TARGET MOVES": either differs by > 15 %. Then the like-for-like comparison is dino T4 vs Isca-∇⁸ (the same filter in both), with T4's criteria re-applied to that target.
  - Also reported: u_eq, the equilibration trend over the last 1,000 d, and the snapshot vs every-step oracle.


> **CORRECTION 2026-11-25 (review round 1):** every dinosaur eddy heat-transport (vT) peak in this file was computed with cp = 13,000 instead of the runs' 12,360 (Isca κ/R), so it is 5.2 % too high. Multiply by 0.951 (e.g. SB81 2.85 → 2.71, sigma 3.01 → 2.86, hybrid+A 2.46 → 2.34 PW, vs Isca 3.03/3.08). The scripts are fixed. KE results are unaffected.

## I-∇⁸ RESULT (finished 14:20 UTC 25 Nov; score_isca_del8.py): TARGET MOVES (pre-registered verdict). PENDING REVIEW (paper-reviewer round 2)
Isca drag_full with resolution-dependent ∇⁸ (the same high-wavenumber filter as dino T4), last 1,800 d of a 3,600-d continuation from res0150. Oracle 1.001; trend +1.1 %/1,000 d.

| run (lvl / mass) | total KE | mean-flow KE | eddy KE | u_eq |
|---|---|---|---|---|
| Isca, exponential cutoff n > 60 (drag_full as published) | 18.94 / 20.69 | 7.43 / 6.36 | 11.51 / 14.33 | −4.4 |
| Isca, ∇⁸ | 12.96 / 14.22 | 8.31 / 8.44 | 4.64 / 5.78 | −4.2 |
| ratio Isca-∇⁸ / Isca-cutoff | 0.68 / 0.69 | 1.12 / 1.33 | **0.40 / 0.40** | |
| dino A (paper filter) / Isca-∇⁸ | 1.08 / 1.03 | 1.26 / 1.24 | 0.76 / 0.72 | −9.0 |
| dino T4 (∇⁸) / Isca-∇⁸ (SAME filter) | 1.55 / 1.65 | 1.45 / 1.54 | **1.72 / 1.81** | −12.3 |

- Verdict (pre-registered): TARGET MOVES. Isca's own eddy KE drops to 0.40× and its mass-weighted mean flow rises by 33 % when its high-wavenumber filter changes from the exponential cutoff to ∇⁸.
- Consequence for C1/GR-13: the "×0.3 dinosaur eddy deficit" compared dino's (paper) filter against Isca's weakly-damped cutoff filter. With the SAME ∇⁸ filter in both codes, dinosaur has MORE eddy KE than Isca (1.7–1.8×), not less. Against Isca-∇⁸, dino with its paper filter is 0.72–0.76×.
- What is consistent across ALL filter pairings: dinosaur's mean flow is stronger than Isca's (1.24–1.54×, mass-weighted) and its equatorial subrotation is 2–3× Isca's (−9…−12 vs −4). Isca's free-atmosphere vertical diffusion (heat + momentum + dissipative heating), missing in dino, remains the leading candidate for that (T5).
- Big-picture reading (hypothesis): in this grey-radiation T85 setup the eddy KE in both codes is very sensitive to the high-wavenumber filter (factor ~2.5 in Isca), so eddy-KE claims in the paper need a filter-sensitivity statement and the filter choice must be stated.

### Same-filter verification (CPU, 2026-11-25)
- Isca: spectral_dynamics passes damping_coeff_vor/div = −1 and damping_order_vor/div = −1 (sentinels), which fall back to the generic damping_coeff/order. Temperature is damped by the generic `damping` (compute_spectral_damping on ts). So vorticity, divergence and T all get resolution-dependent ∇⁸ with coeff 1.157e-4 s⁻¹ at n = 85.
- dino: grid.laplacian_eigenvalues[-1] = −7,482 = −86·87, so τ = 2.4 h × (85·86/(86·87))⁴ = 2.187 h gives identical rates.
| n | 40 | 60 | 80 | 85 |
|---|---|---|---|---|
| Isca ∇⁸ e-folding (h) | 947 | 38.2 | 3.89 | 2.4 |
| dino ∇⁸ e-folding (h) | 947 | 38.2 | 3.89 | 2.4 |

### T4 criteria re-applied to the moved target (as pre-registered)
- eddy KE 8.00 vs 4.64 ± 25 %: FAIL (1.72×, too HIGH).
- mass-weighted mean-flow KE 12.99 vs 8.44 ± 25 %: FAIL (1.54×).
- u_eq −12.3 vs −4.2 ± 2 m/s: FAIL.
### Differences HS (matched, 1.03×) vs grey (1.72×) with the same ∇⁸ filter — candidates
1. Isca free-atmosphere Young–Read vertical diffusion (heat + momentum + dissipative heating): grey only, missing in dino.
2. TIME STEP: Isca drag_full dt = 1,200 s (20 min) vs dino 600 s (10 min); in HS both were 600 s. NOT in the checklist before.
3. Grey radiation / dry convection implementations; resolution (T85 vs T42).

## Review round 2 (2026-11-25) and follow-ups (director-approved)
- C5(a) ACCEPT for the eddy drop (Isca-∇⁸ eddy 0.40× Isca-cutoff). The MEAN-FLOW numbers are PROVISIONAL (probably an upper bound): the reviewer's 600-d blocks show Isca-∇⁸ mean-flow KE still rising (8.5 → 9.2 → 9.7, +14 % over 1,200 d) while total KE looks flat (eddy and mean flow offset). The ratios ×1.12/1.33 (Isca) and dino 1.54× are provisional.
- C5(b) "same filter" qualified: identical damping RATES at every n, but Isca applies it implicitly within leapfrog at Δt 1,200 s with Robert–Asselin filtering, and dino by IMEX-RK at 600 s. The difference is small near the truncation but not zero.
- C1 (GR-13) interpretation WITHDRAWN; measurement kept. Don't headline "dino eddies 1.7× too strong" (equally filter-sensitive). The robust differences are u_eq (dino −9…−12 vs Isca −4.2/−4.4, barely changed by Isca's filter) and the too-strong mean flow.
### Pre-registered follow-ups (launched 14:40 UTC 25 Nov on maths4/maths2)
1. EXT: Isca-∇⁸ continued to 6,120 d after the filter switch (runs 171–184, dt 1,200 s). EQUILIBRATED if the mean-flow KE (mass-weighted, KE of each 600-d block's time-mean flow) changes by < 3 % over the last 1,200 d (two blocks). If not, extend further before quoting mean-flow ratios.
2. DT600: Isca-∇⁸ branched from res0170 at dt 600 s (= dino), runs 171–184. Compared at EQUAL time since the switch with EXT (the same last 1,800 d, days 4,320–6,120 after the switch).
   - dt MATTERS if the eddy KE or mass-weighted mean-flow KE differ by > 15 %, or u_eq by > 2 m/s.
   - Otherwise dt is ruled out as the HS-vs-grey difference.

## Follow-up RESULTS (25 Nov, score_isca_del8_ext.py). PENDING REVIEW (round 3)
**(1) Isca-∇⁸ equilibration (600-d blocks after the filter switch).**
- Mass-weighted mean-flow KE: 4.4, 3.7, 6.0, 8.5, 9.7, 10.8, 12.1, 12.7, 13.2, 13.3.
- Last-two-block change +0.8 % (< 3 %), so EQUILIBRATED at ~6,000 d.
- Eddy KE settles at ~3.9 (lvl) / 4.5 (mass); u_eq −4.4.
- The earlier provisional Isca-∇⁸ mean-flow value (8.4, mass) was a mid-adjustment snapshot. The equilibrated value is 13.0, i.e. 2.0× Isca-cutoff's 6.4, not 1.33×.

**(2) Δt control (last 1,800 d, equal time since the switch): dt does NOT matter (pre-registered).**
- DT600 / EXT(dt 1,200): eddy 1.02/1.04, mean flow 1.00/1.01, Δu_eq −1.0 m/s.
- dt is RULED OUT as the HS-vs-grey difference.

**(3) dino vs the equilibrated equal-filter target (Isca-∇⁸, last 1,800 d: total 15.25/17.70, mean-flow 11.27/12.98, eddy 3.98/4.72, u_eq −4.5):**

| dino run | eddy / Isca-∇⁸ (lvl/mass) | mean-flow / Isca-∇⁸ | u_eq |
|---|---|---|---|
| T4 (∇⁸, same filter) | 2.01 / 2.21 | **1.07 / 1.00** | −12.3 vs −4.5 |
| A (paper filter) | 0.88 / 0.89 | 0.93 / 0.81 | −9.0 vs −4.5 |

- With the same ∇⁸ filter at equilibrium, dino MATCHES Isca's mean-flow KE (1.00–1.07). The earlier "dino mean flow too strong" (1.4–1.5×) was a different-filter / not-equilibrated comparison: WITHDRAWN.
- Remaining like-for-like differences (same filter, same dt, equilibrated):
  - (i) dino eddy KE ~2× Isca's;
  - (ii) dino equatorial 1-bar wind −12.3 vs −4.5 m/s.
- Candidates left (hypotheses): Isca vertical diffusion (heat + momentum + dissipative heating; grey only, consistent with HS matching), grey-radiation/convection implementation differences, T85 resolution.
- Note: the paper per-field filter (A) happens to land closer to Isca-∇⁸ in eddy KE (0.88×), for a different reason.
- dino T4's own equilibration: +0.2 %/1,000 d over 6,000 d (OK).

## Review round 3 (minor; T5 may proceed): block series + asymptote fits (blocks_fit.py, 600-d blocks, mass-weighted)
- Isca-∇⁸: mean-flow KE asymptote 14.57 ± 0.47 (τ ≈ 2,050 ± 260 d); the last block (13.33) is 8.5 % below it. Eddy asymptote 4.50 ± 0.12 (last block 4.59). u_eq −4.4.
- dino T4: the mean flow FLUCTUATES (blocks 23.2, 26.6, 22.0, 17.4, 15.8, 14.6, 14.7, 15.8, 16.7); fit asymptote 15.44 ± 0.48, last block 8 % above it. Eddy asymptote 7.38 ± 0.43. u_eq −10…−12.8. The earlier "+0.2 %/1,000 d" was a total-KE trend and hid this ±10 % mean-flow wander.
- REVIEWED same-filter differences (dino T4 vs Isca-∇⁸, both on asymptotes):
  - eddy KE ~1.6× (asymptotes; 2.0–2.2× on the last 1,800 d);
  - u_eq −10…−13 vs −4.4 m/s;
  - mean-flow KE COMPARABLE (~0.9–1.07; asymptote ratio 1.06). Caveat: Isca-∇⁸ was still ~5–12 % below its asymptote in the scored window.
- Future criteria use a trend-with-CI or asymptote fit, not a two-block test. T5 is scored against the Isca-∇⁸ ASYMPTOTES: eddy 4.50 ± 0.12, mean flow 14.57 ± 0.47 (mass), u_eq −4.4.

## T5 (approved after review round 3): T4 + Isca-style full Young–Read vertical diffusion
- Code (2026-11-26): vertical_diffusion.make_step_filter(dissipative_heating=True) returns the momentum-diffusion KE loss as local heat (Isca vert_diff do_conserve_energy form). Heat and momentum use increment form. The new `.with_t00(C)` acts directly on the t00-offset carrier (run_integration_chunked uses it automatically). Flags: --vdiff --vdiff_mode both --vdiff_dissheat --vdiff_isca_heights.
- CPU checks (vdiff_full_checks.py, T4 end state):
  - (1) carrier path = direct path to 1e-10 (float64);
  - (2) total energy (cp T + KE) conserved: change = 3e-4 of the KE removed (without dissipative heating it would be −1);
  - (3) float32 carrier-path T-increment error 1.3e-5 vs increment 1.4e-2 (0.09 %); l=0 rel. error 9e-4.
- Run: from the T4 end state, 6,000 d at dt 10 min, del_flux 0. Watch the first chunks for the old pole-row heat-vdiff instability (pole-row EKE, T extremes).
- Pre-registered criteria vs the Isca-∇⁸ ASYMPTOTES (round 3), with T5's own asymptote fit (600-d blocks, A − B·exp(−t/τ)):
  - eddy KE (mass) vs 4.50: MATCH within ±25 % (3.4–5.6); IMPROVED if below T4's 7.38 by > 25 % (< 5.5);
  - mean-flow KE (mass) vs 14.57: within ±25 %;
  - u_eq vs −4.4: MATCH within 2 m/s; IMPROVED if > 3 m/s closer than T4 (−12.3);
  - thermal state: T_zm RMS below the sponge ≤ 1.0 K vs Isca-∇⁸.

## T5 RESULT (finished 03:38 UTC 26 Nov; blocks_fit.py T5, score_T4.py with ISCA_REF = Isca-∇⁸ last 1,800 d)
600-d blocks (mass-weighted mean-flow / eddy / u_eq): 5.9/3.0/−7.7, 10.5/3.9/−9.3, 10.8/4.1/−8.6, 10.5/3.6/−8.1, 10.6/3.7/−8.3, 10.8/3.7/−8.2, 11.0/3.7/−8.2, 11.0/3.7/−8.2, 11.1/3.7/−8.1.
- Eddy: asymptote 3.66 ± 0.02.
- Mean flow: still creeping up ~+1 %/1,000 d (the exponential fit is degenerate; use the last block, 11.1).
- Last 1,800 d: total 12.49/14.75, mean-flow 9.81/10.98, eddy 2.68/3.77, u_eq −8.1.

| criterion (pre-registered, vs the Isca-∇⁸ asymptotes) | T5 | verdict |
|---|---|---|
| eddy KE (mass) 4.50 ± 25 % | 3.77 (0.84×) | **MATCH** (T4 was 1.6–2.2×) |
| mean-flow KE (mass) 14.57 ± 25 % | 10.98–11.1 (0.75–0.76×) | borderline (0.85× vs the Isca-∇⁸ last window 12.98) |
| u_eq −4.4 within 2 m/s | −8.1 | FAIL, but IMPROVED (4.2 m/s closer than T4) |
| T_zm RMS below sponge ≤ 1.0 K | 2.13 K | **FAIL** (T4 0.56 K) |

- New problem: T5 is 2–3 K WARMER than Isca throughout the deep atmosphere, nearly latitude-independent (global-mean dT +0.9 at 0.2 bar, +1.8 at 0.5, +2.4 at 1.3, +2.7 at 2 bar). T4 was within 0.6 K.
- Hypotheses (unchecked):
  - (a) dino's vertical HEAT diffusivity differs from Isca's (K_m at 1 bar was 875 vs 570 m²/s on a T1 state; K_t not yet compared with Isca's saved diff_t);
  - (b) the isca_heights choice;
  - (c) an energy-path difference (heat diffusion of static energy plus the dissipative heating).
- Next (CPU only): compare dino K_t (from the filter's young_read_diffusivity on T5 snapshots) with Isca-∇⁸'s diff_t by level/latitude; check the T5 column heat budget.
### T5 warming diagnosis, step 1 (kt_compare.py, CPU)
- dino K_t (T5 state, time-mean of instantaneous K) vs Isca-∇⁸ diff_t, global means:
  - 0.55 bar: 479 vs 192 m²/s;
  - 0.78 bar: 865 vs 605;
  - 1.09 bar: 934 vs 700;
  - 1.53 bar: 815 vs 578;
  - 2.14 bar: 1,876 vs 1,649.
  - So dino mixes heat 1.1–2.5× more strongly.
- ORACLE: dino's Young–Read formula applied to Isca's OWN 10-d snapshots reproduces Isca's diff_t to ≤ 1.5 % at every level (192.6 vs 191.9, 604.4 vs 604.8, 700.2 vs 699.8, …). So the K formula and heights are implemented identically, and the larger K comes from dino's different STATE (weaker static stability and/or stronger shear in the 0.5–2 bar layer). Cause and effect are not separated yet: stronger downward heat mixing could itself warm the deep layers.
- Open (hypotheses): why the dino state differs (radiation/convection implementations, energy paths). A heat-budget comparison (radiative and convective heating profiles) is the next CPU step. dino output currently lacks tendency diagnostics, so that needs a short diagnostic run.
### T5 warming diagnosis, step 2 (27 Nov, REVISED after review round 4): a float32 energy leak in the vertical HEAT diffusion, fixed (PENDING REVIEW, GR-23)
- Drift, not a new equilibrium: T5's global-mean T rises nearly linearly over all 6,000 d (+3.3 K at the bottom level; column storage 3.6 → 2.0 W/m², declining slowly as OLR responds). Isca-∇⁸ is steady (+0.06 K over 3,000 d); T4 stores ~0.17 W/m².
- **Main evidence (GPU, same T4 start, matched window):** T5fix (increment form) stores 0.21 W/m² over days 10–30; T5 (old code) stored 2.93 W/m². Whether the fix removes the whole warming is EXPECTED, not shown, until T5fix passes its 300–600 d check and is scored for T_zm RMS.
- **Offline one-step check (CPU; vdiff_energy_f32.py run on the code T5 ran, f55dc19, in a detached worktree; reproduces the reviewer):** mass-weighted Δ(cp T + KE) per vdiff step = **+0.90 W/m² (T4 state), +0.29 (T5 state)**; float64 ≤ 5e-4; fixed code ±0.002. The +3.60/+2.69 in the first version of this note did NOT reproduce (it's deterministic across repeats; how those numbers arose is not identified) and is WITHDRAWN. On CPU the one-step leak is only ~⅓ of T5's GPU storage rate, so the GPU-compiled path probably leaks more (GPU one-step old-vs-fixed check: next free GPU slot).
- **Mechanism (vdiff_diag_rounding.py):** the old code solved A s_new = s for the FULL static energy s = T + (g/cp) z (~110–600 K) in float32, and a float32 A⁻¹ doesn't preserve constants. The leak scales with |s|, as in the reviewer's offset test. Split on the T4/T5 states, relative to an exact float64 solve:

| term | T4 | T5 |
|---|---|---|
| float32 rounding of diag = 1 − sup − sub (row sums ≠ 1), alone | −0.31 W/m² | −0.70 W/m² |
| float32 Thomas elimination/back-substitution arithmetic on full s | +1.20 | +1.05 |
| total (= the measured old-code leak) | **+0.89** | **+0.34** |

  So the reviewer's diag-rounding hypothesis is real but of the opposite sign: the warming comes from the float32 solve arithmetic on O(100 K) values. The increment form solves for the increment from inter-level differences, so both terms scale with |d| (~1e-2 K), not |s|.
- Fix (vertical_diffusion.py, 6aac125): increment-form solve, used for momentum too. Momentum and dissipative heating conserved already (heat channel only). New regression test test_float32_increment_conserves_energy_tightly: float32, 40 levels at 110–560 K, |Σ dp dT| < 1e-5 Σ dp |dT|, with T offsets 0 and +300 K. The fixed code passes; the old code fails by 40–200×.
- **Kill-rule interpretation (revised):** if T5fix stores > 0.3 W/m² at 300–600 d, stop it, then do a GPU one-step energy check (old vs fixed) plus the TOA budget (OLR − absorbed − internal flux). Don't conclude "the leak survives" before those.
- **Affected runs (float32 vertical HEAT diffusion):**
  - T5 (…_vdiffD_…_T5): the thermal FAIL (GR-22) is expected to be an artefact, pending T5fix.
  - Sep–Oct 3D runs (run_grey_radiation_with_diffusion_t85_del_flux_0.0.py, run_grey_radiation_t85_iscaIC_sponge_test.py; heat only, no t00 carrier, so likely a larger leak). Their conclusions (the diffusion-hypothesis test; the "pole-row heat-vdiff instability") were already superseded and shouldn't be cited.
  - Column model (jupiter_column_model.py): precision NOT verified; check before citing its diffusion results.
  - Not affected: T1 (momentum only), and everything without --vdiff (sweep, T4, keheat runs).
- **T5fix 600-d early-kill check (27 Nov): PASS.** Column storage per 30 d falls 0.20 → 0.13 W/m² (days 300–600 ≈ 0.14), T4-like (0.17); T5 over the same window: 3.55–3.29 W/m². The run continues to 6,000 d, then it's scored against the pre-registered criteria (incl. T_zm RMS ≤ 1 K).
## T5fix RESULT (finished 21:25 UTC 27 Nov; 6,000 d from the T4 end state; score_T4.py with ISCA_REF = Isca-∇⁸, blocks_fit.py T5fix)
600-d blocks (mass-weighted mean-flow / eddy / u_eq): 4.46/2.36/−6.1, 4.38/2.33/−4.9, 6.28/2.48/−4.9, 8.21/2.76/−4.9, 9.93/3.08/−5.2, 11.52/3.50/−5.4, 12.73/3.67/−5.8, 13.81/3.96/−5.9, 14.60/4.04/−6.2.
- NOT equilibrated: KE rises +4.8 %/1,000 d over the last 1,800 d. The spin-up shape resembles Isca-∇⁸'s own (mean flow drops, then grows over thousands of days).
- Fits (A − B·exp(−t/τ)): mean flow 19.70 ± 0.57 (τ 3,665 ± 244 d, longer than the run); eddy 5.48 ± 0.91 (τ 4,582 ± 1,993 d, poorly constrained).
- Last 1,800 d vs Isca-∇⁸ last 1,800 d (mass): total 18.52/17.70, mean 13.24/12.98 (1.02×), eddy 5.28/4.72 (1.12×), u_eq −6.2 vs −4.5.

| criterion (pre-registered, vs the Isca-∇⁸ asymptotes) | T5 | T5fix | verdict |
|---|---|---|---|
| T_zm RMS below sponge ≤ 1.0 K | 2.13 K | **0.21 K** | **PASS** (the thermal FAIL was the leak) |
| eddy KE (mass) 4.50 ± 25 % | 3.77 | asymptote 5.48 ± 0.91 (1.22×); last block 4.04 | MATCH (nominal; the fit is uncertain) |
| mean-flow KE (mass) 14.57 ± 25 % | 10.98 | asymptote 19.70 ± 0.57 (1.35×); last block 14.60 | FAIL on the extrapolated asymptote (τ > run length); matches at the last block |
| u_eq −4.4 within 2 m/s | −8.1 | −6.2 (last block, still drifting −0.3/600 d) | MATCH, marginal (1.8 m/s), trending away |

- Conclusion: the deep warming is gone (0.21 K), so GR-22's thermal FAIL was the float32 leak (confirmed). The dynamics are not converged, and the mean-flow fit extrapolates beyond the run. Settling the mean-flow and u_eq verdicts needs an extension (~4,000 d) or acceptance of the fit.
## GPU one-step energy check (27 Nov, A40; vdiff_energy_f32.py, float32 carrier path; old = f55dc19 in a detached worktree)
| state | old code, GPU | fixed code, GPU | old code, CPU (round 4) |
|---|---|---|---|
| T4 end | **+3.60 W/m²** | −0.003 | +0.90 |
| T5 end | **+2.69 W/m²** | −0.001 | +0.29 |
- The GPU leak (+3.60 on the T4 start state) equals T5's storage over its first 30–600 d (3.55–3.65 W/m²). The leak therefore accounts for the WHOLE T5 warming on the device where it ran. The fix conserves to ≤ 0.003 W/m² on GPU.
- The withdrawn "offline" table (+3.60/+2.69) matches these GPU numbers to 4 digits. That first run evidently executed on the GPU, not the CPU, and the GPU (different float32 kernels) leaks ~4–9× more than the CPU. So the withdrawn numbers were correct GPU numbers, mislabelled as CPU.
## T5fix extension (approved 27 Nov; +4,020 d (chunk multiple) from the T5fix end state, tag _T5fixext; days 6,000–10,020; "last" windows end at 10,020). PRE-REGISTERED before launch
- Series: T5fix (0–6,000 d) + extension, concatenated; mass-weighted KE definitions as in GR-12 / score_T4.py; Isca reference = Isca-∇⁸ asymptotes (mean flow 14.57 ± 0.47, eddy 4.50 ± 0.12, u_eq −4.4).
- Convergence criterion: |linear trend of mass-weighted total KE| < 1 %/1,000 d over the LAST 2,000 d (days 8,000–10,000; 10-d snapshots), AND the last two 600-d block mean-flow values differ by < 3 %.
- Metric windows: score table = last 1,800 d (8,200–10,000); block series = 600-d blocks over 0–10,000; asymptote refit A − B·exp(−t/τ) from day 1,200 on the full series.
- Mean-flow verdict, ±25 % band around 14.57 = 10.9–18.2:
  (a) converged, last-1,800-d mean flow inside the band → MATCH;
  (b) converged, outside the band → FAIL (report the ratio);
  (c) not converged → use the refit asymptote: 1σ interval inside the band → MATCH (extrapolated); entirely outside → FAIL (extrapolated); straddling the edge → UNDETERMINED;
  (d) whatever the outcome: if the refit asymptote differs from the current 19.70 ± 0.57 by > 2σ, say the 6,000-d fit was unreliable. No further extension without the director.
- Same windows and logic for eddy KE (band 3.4–5.6) and u_eq (within 2 m/s of −4.4). Thermal: T_zm RMS below the sponge must stay ≤ 1.0 K.
## T5fix extension RESULT (finished 01:49 UTC 28 Nov; T5fixext_score.py + score_T4.py on the extension, Isca-∇⁸ reference)
600-d blocks 0–9,600 d (mass-weighted mean-flow / eddy / u_eq): …5,100: 14.60/4.04/−6.2; 5,700: 14.76/4.40/−6.5; 6,300: 13.49/4.90/−5.1; 6,900: 12.78/4.83/−2.3; 7,500: 13.39/4.53/−2.2; 8,100: 13.98/4.56/−2.8; 8,700: 14.30/4.66/−3.3; 9,300: 14.32/4.96/−4.1.
- Convergence (pre-registered): total-KE trend over days 8,030–10,020 = **+4.4 %/1,000 d** (> 1 %), so NOT converged, although the last two mean-flow blocks agree within 0.1 %. The trend comes from eddy KE, which is still rising. The mean flow has levelled off.
- Refit from day 1,200: mean flow **14.20 ± 0.34** (τ 1,464 ± 277 d); eddy **5.20 ± 0.28** (τ 3,542 ± 882 d).
- Last 1,800 d (8,220–10,020) vs Isca-∇⁸ last 1,800 d (mass): mean 12.72/12.98 (0.98×); eddy 6.59/4.72 (1.40×; per-half 1.10/1.12×). This is a real model DIFFERENCE, not a windowing artefact: under the same definition Isca's 1,800-d-vs-half eddy values move only −0.3/+0.2, against dino's −1.6/+1.9, so dino's low-frequency mean-flow variability is ~5–8× Isca's (review CLOSEOUT_REVIEW.md); u_eq −4.1 vs −4.5; T_zm RMS 0.20 K.

| criterion (pre-registered rule) | outcome | verdict |
|---|---|---|
| mean-flow KE, band 10.9–18.2 | unconverged → rule (c): refit 14.20 (formal ±0.34; quote the late-block range 12.8–14.3), inside the band (0.97× the Isca asymptote 14.57) | **MATCH (extrapolated)** |
| rule (d): refit vs 6,000-d fit 19.70 ± 0.57 | differs by ~10σ | the 6,000-d fit was UNRELIABLE (its 1.35× is withdrawn) |
| eddy KE, band 3.4–5.6 | rule (c): refit 5.20 ± 0.28, 1σ inside (1.16× the Isca asymptote 4.50); 2σ reaches 5.76, beyond the band | **MATCH (extrapolated)**, at the top of the band and still rising; 1.40× over the 1,800-d window |
| u_eq within 2 m/s of −4.4 | −4.1 (last 1,800 d); blocks −2.2 … −4.1, drifting | **MATCH** (drifting) |
| T_zm RMS ≤ 1.0 K | 0.20 K | **PASS** |

- Conclusion: with Isca-style full vertical diffusion (fixed), dinosaur (hybrid + A + ∇⁸) matches Isca-∇⁸ in mean-flow KE, u_eq and the thermal state, with eddy KE at the top of the band and still rising. All four pre-registered criteria are met (two of them on extrapolation). No further extension without the director.
- Review (CLOSEOUT_REVIEW.md, 30 Nov): ACCEPT. The reviewer reproduced the GPU one-step check (old +3.595/+2.693, fixed −0.003/−0.001) and retracted the round-4 REJECT. **The leak is device-dependent:** GPU +3.60/+2.69 vs CPU +0.90/+0.29 W/m² on the same states and code (different float32 kernels). The extension blocks and refits reproduce. Note: T5fixext_score.py's in-loop trend ends at day 9,600 (+3.54 %/1000 d); the quoted +4.4 % is the separate full-window (8,030–10,020) calculation. Both fail the 1 % rule.
- D68 (Stephen, 30 Nov): the PAPER CONFIG is hybrid core + A (uniform return) + all-field ∇⁸ high-wavenumber filter + fixed full Young–Read vertical diffusion with dissipative heating (= the T5fix flags), adopted now that the review has passed.
## D68 production sweep: PRE-REGISTRATION (written 30 Nov before the first launch; director approval 30 Nov)
- Config (D68): hybrid core + A (uniform return) + all-field ∇⁸ high-wavenumber filter (τ 2.19 h) + fixed full Young–Read vertical diffusion with dissipative heating (= T5fix flags); T85, dt 10 min, small Jupiter.
- Runs:
  - del_flux +8, −8, then +4, −4, FROM SCRATCH (D17): Isca global-mean T IC at rest, 540-d spin-up (dt 5), main to day 15,030, then a 2,010-d high-frequency segment (4-hourly, polar/1-bar subset via hf_subset.py; full chunks deleted after verified subsetting). Driver run_sweep_d68.sh. Two at a time.
  - del_flux 0: the T5fixext lineage (10,020 d, branched from T4, approved) + the same 2,010-d high-frequency segment (run_d0_hf_ext.sh). Caveat: not from scratch. If Stephen allows branching, ±4 may branch from T5fixext instead (director to confirm).
- Cost (A40, ~1.05 GPU-h per 1,000 d alone at dt 10): ~19 GPU-h per from-scratch run, ~76 total; del_flux 0 high-frequency ~2.5.
- Gates:
  - (i) at ~600 d: finite, T within 50–1,000 K, no grid-scale blow-up (pole-row/edge KE < 10 % of total);
  - (ii) at the end of main: column storage over the last 2,000 d < 0.3 W/m² (energy leak/drift check);
  - (iii) convergence, as for T5fix: |mass-weighted total-KE trend| < 1 %/1,000 d over the last 2,000 d of main, AND the last two 600-d mean-flow blocks within 3 %. If it fails, report the A − B·exp(−t/τ) refit asymptotes (from day 1,200) with 1σ; any extension needs the director.
- Metrics (main, last 1,800 d, 10-d snapshots; GR-12 mass-weighted definitions; u, v with clip=False): total/mean-flow/eddy KE; u_eq and 1-bar jet latitudes, including the LAST-jet latitude per hemisphere; implied AHT peak (the direct AHT is filter-sensitive, so it's not a headline); polar-cap EKE 70–85°; T(p) global mean and polar top.
- High-frequency segment: vortex census (n ≤ 60, as vortex_census.py) + frame-to-frame linking; polar KE spectra (polar_spectra.py). Polar fluxes are not used (boundary residual).
- Headline comparisons: each metric vs del_flux, with the filter-sensitivity table (filter_sensitivity.md) as the uncertainty for KE, polar EKE and direct AHT.
- Sweep gate (i) (30 Nov 12:20, sweep_gate1.py): +8 at total day 600 and −8 at 630 both PASS (finite; T 112–235 K; pole-row KE ≤ 0.01 %; n > 80 KE ≤ 0.014 %).
### D68 sweep amendment (D72, Stephen 1 Dec), written before the ±4 launch
- ±8: from scratch (unchanged).
- ±4: BRANCHED from the T5fixext end state (del_flux 0, 10,020 d): main 6,000 d + a 2,010-d high-frequency segment (run_sweep_d68_branch.sh; ~8.5 GPU-h each). Convergence rule and metrics as above (last 2,000 d / last 1,800 d of main). Branched lineage: ±4 and 0 share the del_flux-0 deep-layer history, ±8 don't. When comparing across del_flux, state which runs are from scratch.
- T170 −8/0/+8: LOCAL on the A40 (D72), queued after the T85 sweep.
  - Start: interpolated from the matching T85 D68 end states (interp_t85_to_t170.py; −8/+8 from the from-scratch runs, 0 from T5fixext), at dt 5 min, D68 flags with --trunc 170.
  - Length: main 6,000 d + 500-d high-frequency segment.
  - Cost: ~3.8 GPU-h/1,000 d (T170, measured without vdiff) + vdiff ≈ 4.2 → ~27 GPU-h each, ~82 total. Running 2 at a time is not allowed (T170 alongside anything is > 2× slower).
  - Before launch: (a) set the ∇⁸ τ at T170 by Isca's resolution_dependent rule (to verify, not assumed); (b) a 20-d smoke test (finite, gate (i)).
  - Same gates, convergence rule and metrics as T85. T85-vs-T170 differences are reported as resolution sensitivity.
### D68 sweep ±8 gates (ii)/(iii) (1–2 Dec; sweep_score.py, main 14,490 d after the 540-d spin-up)
- −8: (ii) storage +0.030 W/m² PASS. (iii) KE trend +1.07 %/1,000 d (just over 1 %), last mean-flow blocks +0.5 %, so formally NOT converged (marginal). Refit: mean flow 7.86 ± 0.06 (τ 1,908 d), eddy 2.19 ± 0.01; the last block (7.81/2.25) is within 1–3 % of the asymptote. u_eq −6.5.
- +8: (ii) storage −0.029 W/m² PASS. (iii) KE trend +3.27 %/1,000 d and last blocks +11.7 %, so NOT converged by the rule. The refit is degenerate (mean flow 44.4 ± 0.9, τ 54 ± 89,549 d).
  - The cause is VARIABILITY, not drift. After a ~2,000-d spin-up, the 21 blocks (2,100–14,400 d) have no trend (total +0.35 %/1,000 d; mean flow +0.61; eddy −0.17). They show a large low-frequency exchange between mean flow and eddies: mean flow 44.4, sd 3.8; eddy 21.7, sd 5.2; correlation −0.56; periods ~2,000–3,000 d.
  - A 2,000-d trend window can't converge under that variability.
  - PROPOSED deviation (needs director/reviewer sign-off; not applied): for +8, use the block series from day 2,100 as the stationarity test (trend < 1 %/1,000 d: PASS). Metrics would be long-window means over 2,100–14,490 d, with the block sd/√n (autocorrelation-corrected) as the uncertainty, instead of the last 1,800 d.
  - Without the deviation, the +8 last-1,800-d metrics carry ~10–25 % sampling uncertainty from this variability.
### ±8 reporting (director 2 Dec): pre-registered verdicts + POST-HOC analysis (post hoc = proposed after seeing the data; pending paper-reviewer)
- PRE-REGISTERED verdicts (rule iii): −8 NOT converged (KE trend 1.07 %/1,000 d vs the 1 % limit); +8 NOT converged (3.27 %/1,000 d, last blocks +11.7 %).
- −8 alongside: refit asymptotes mean flow 7.86 ± 0.06, eddy 2.19 ± 0.01 (τ ~1,900 d); the last block is within 1–3 %.
- POST HOC, +8 only: block-series stationarity from day 2,100 (21 × 600-d blocks), trend total +0.35 %/1,000 d (mean flow +0.61, eddy −0.17). Long-window means over 2,100–14,490 d, ± s.e. corrected by lag-1 autocorrelation (n_eff = n(1−r)/(1+r)):

| metric (mass-weighted) | mean | block sd | lag-1 r | n_eff | s.e. |
|---|---|---|---|---|---|
| mean-flow KE | 44.43 | 3.75 | +0.10 | 17.2 | 0.90 |
| eddy KE | 21.66 | 5.20 | +0.30 | 11.4 | 1.54 |
| total KE | 66.09 | 4.40 | +0.07 | 18.2 | 1.03 |
| u_eq (1 bar) | −6.35 | 1.79 | +0.50 | 7.0 | 0.68 |

- Mean flow and eddies are anti-correlated (r = −0.56). The day-2,100 start is a post-hoc choice (visual end of spin-up).

### ±4 (and 0) rule, PRE-REGISTERED 2 Dec BEFORE any ±4 output was viewed (no ±4 chunk has been opened or scored)
- PRIMARY: rule (iii) as pre-registered (last 2,000 d of main; KE trend < 1 %/1,000 d AND last two 600-d mean-flow blocks within 3 %), with metrics over the last 1,800 d.
- SECONDARY (always reported alongside, whatever the primary outcome):
  - Stationarity on 600-d blocks from day 1,800 of the 6,000-d branch main (7 blocks): |trend| < 1 %/1,000 d.
  - Long-window means over 1,800–6,000 d, ± s.e. with the lag-1-autocorrelation n_eff, as in the +8 table.
  - The 1,800-d start is fixed now (a fixed choice; the "≥ 3 τ" justification is withdrawn, since τ is 1,500–3,500 d).
- AMENDMENT (round 5, 2 Dec, still BEFORE viewing any ±4 output):
  - Trend: report it with a 95 % CI, using the snapshot integral timescale (n_eff = record length / (2 × integral timescale of the 10-d KE series)), not only the point value.
  - Mean-flow/eddy partition: on 1,800-d windows (the mean flow = KE of each 1,800-d window's time-mean flow), the same as for the other members. Over 1,800–6,000 d that's two full windows, + the high-frequency segment as a third.
  - Headline metrics: total KE and u_eq (partition-independent). The partition is quoted with its window length.
- For del_flux 0 (T5fixext, already seen), the same secondary analysis over 8,220–10,020 d + the high-frequency segment is labelled POST HOC.
### Round 5 revisions (2 Dec; reviews/greyrad/round5)
- −8: mean-flow asymptote 7.86 ± 0.1 (reviewer's rounding). The eddy "tight asymptote" is WITHDRAWN: fits started later give 2.31–2.34, the last block (2.25) is already above 2.19, and eddy KE is still rising at +1.1 ± 0.2 %/1,000 d (reviewer). Report −8 eddy as "≥ 2.25 and rising". Last 1,800 d (12,690–14,490): mean flow 7.70, eddy 2.25, total 9.95, u_eq −6.5.
- +8, partition on 1,800-d windows (sweep_windows.py; mean flow = KE of each 1,800-d window's time-mean flow; 6 windows, 2,100–12,900 d; mean ± s.e.):

| window start (d) | mean flow | eddy | total | u_eq |
|---|---|---|---|---|
| 2,100 | 30.57 | 38.19 | 68.75 | −7.9 |
| 3,900 | 36.73 | 26.64 | 63.38 | −4.7 |
| 5,700 | 18.43 | 47.03 | 65.46 | −6.6 |
| 7,500 | 38.91 | 25.07 | 63.98 | −3.9 |
| 9,300 | 24.17 | 45.00 | 69.17 | −7.7 |
| 11,100 | 40.37 | 25.95 | 66.32 | −6.1 |
| **mean ± s.e.** | 31.5 ± 3.6 | 34.6 ± 4.1 | **66.2 ± 1.0** | **−6.1 ± 0.7** |

  - Consistent with the reviewer's 31.1 ± 3.1 / 35.0 ± 3.7; the small difference is window alignment.
  - The +8 mean/eddy partition depends on window length (600 d: 44/22; 1,800 d: 31.5/34.6; whole record ~18/49). That's because the low-frequency mean-flow variability is so large, so the 600-d table above is SUPERSEDED for the partition.
  - HEADLINE +8 metrics: total KE 66.2 ± 1.0 and u_eq −6.1 ± 0.7. The partition is always quoted with its window (1,800 d, as for the other members).
- ±4 gate (i) (1 Dec 22:15): both PASS at day 630 (finite; T 110–236 K; pole-row KE ≤ 0.02 %; n > 80 KE 0.003 %).
