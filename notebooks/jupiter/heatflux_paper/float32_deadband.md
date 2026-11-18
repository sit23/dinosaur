# Float32 deadband in the global-mean temperature (found 2026-11-16, branch greyrad-keheat)

## Finding
- The state is float32. temperature_variation is stored relative to ref_temps (jgu.initial_state, 288 K-type reference).
  - So the l=0 coefficient per level is large: about −556 nondim, i.e. the nodal-mean T_var is −54 to −175 K.
  - Its float32 spacing (ulp) is 1.5e-5 to 6e-5 K.
- test_t00_deadband.py, run from the T85 −8 sweep checkpoint with the validated config (all forcings, sponge, filters, dt = 5 min): **T00 changed on 0 of 100 steps at all 40 levels.**
  - The per-level global-mean tendency is 0.001–0.2 ulp per step, so it rounds to zero every step.
  - The global-mean T(p) is frozen. Only tendencies above 0.5 ulp per step (0.03–0.5 W/m² per layer; 7.1 W/m² summed over the column) can change it.
  - At this snapshot the frozen net tendency is −0.8 W/m² for the column, up to −0.21 W/m² per layer.
- So the equilibrium mean T(p) is where the spin-up stalled when tendencies fell below the deadband, not where heating balances.
  - Likely contributors: the constant 0.15–0.2 W/m² "numerical sink", part of the 0.57 K T(p) RMS vs Isca, and AHT direct vs implied. Hypotheses only; not yet tested.
- The KE-to-heat filter (test_keheat_filter.py) shows the same problem directly. The exact heat field conserves KE to 1e-7, but only 4.5e-6 of the global-mean heat survives the float32 add, because the increment is 0.01–0.25 ulp.
- The T170 runs (same config) have the same deadband.

## Ruled out
- --ref_t icgm, i.e. ref_temps near the actual profile: blew up from the Isca IC (jet_discrepancy.md:252). It also changes the semi-implicit operator.
- float64 on the A40: FP64 runs at 1/32 rate.

## Reconciling with the sweep's "deep T still cooling" (director's condition 1)
t00_from_chunks.py computes the exact Gauss-quadrature global mean per level from every saved 10-d snapshot of the sweep runs (days 0–10,000, starting from the validated equilibrium). The cos(lat)-weighted means used by sweep_drift.py agree to ≤ 2e-4 K, so weighting is not the issue.

| level | del_flux 0: change over 10,000 d | del_flux +8: change | +8: snapshots that moved > 1e-4 K |
|---|---|---|---|
| 0 (top) | 0.00000 K | 0.00000 K | 0 / 999 |
| 10 | 0.00000 K | −0.119 K | 18 / 999 |
| 20 | −0.012 K | −0.008 K | 4 / 999 |
| 30 | −0.015 K | −0.342 K | 257 / 999 |
| 35 | −0.016 K | −0.716 K | 362 / 999 |
| 39 (bottom) | −0.017 K | −1.58 K | 900 / 999 |

So the deadband bites near equilibrium only.
- A level's mean T moves while its net global-mean heating exceeds about 0.5 ulp per step (or occasionally does, through transient fluctuations), and stalls once the imbalance falls below that.
- +8 starts far from its new equilibrium, so its deep levels moved by up to 1.6 K. The upper levels never moved, at either del_flux.
- The late +4/+8 "cooling of ~0.04 K per 1,000 d" is this deadband-limited creep, not a physical relaxation. The fitted τ of 7,800–10,000 d has no physical meaning.
- At del_flux 0 the profile was frozen throughout. "Equilibrated" meant "stalled".
- Data: /disca/share/sit204/dinosaur_runs/t00_series_df{0,8}.npz.

## Fix (implemented, commit b2f5b28): `--t00_offset`
- jgu.imex_rk_sil3_t00_offset is an exact clone of dinosaur's IMEX-RK (SIL3 tableau captured from imex_rk_sil3). It returns the increment Δ instead of y0 + Δ.
- The state carried between steps is y′ = y − C, where C is the per-level l=0 T at the start of the run. Each step evaluates every stage on y′ + C exactly as before, then sets y′ ← y′ + Δ. The carrier's l=0 entries are small (their ulp is ~|drift| × 6e-8), so the increments survive.
- Filters act on y′ unchanged, since the per-field filters scale l=0 by exactly 1. Saved chunks and checkpoints get +C added back, so the file formats are unchanged.
- This is the "keep only the 40 l=0 numbers precise" variant the director suggested. It needs no float64 and no change to dinosaur itself; the precision comes from storing the offset separately. Each restart re-bases C, which costs one rounding per checkpoint at most, not one per step.
- The post-step KE-to-heat filter (--keheat) now works as well: its heat lands on the carrier.
- Tests (test_t00_deadband.py, −8 equilibrium):
  - T00 changed on 100/100 steps at all 40 levels (it was 0/100).
  - One step matches the original to rounding: vorticity is bit-identical; divergence, ps and T differ by ≤ 1e-6 K because the final sum is associated differently.

## Branch tests (condition 3)
- First attempt (2026-11-16 evening): the T85 branch on the GPU alongside T170 slowed T170 from 612 s to 1,310 s per chunk, more than 2×. I stopped it after 200 d. CPU (16 cores) needs over 10 min per 5 d, which is impractical.
- So run_t00_branches.sh now auto-starts when T170.done appears: a detached `until` loop, PID 2481038, which can be cancelled with kill.
  - Runs: 0 and −8, each with --t00_offset and with --t00_offset --keheat, 2,000 d each, ~53 min each on a free GPU.
  - The df0 --t00_offset run resumes from its 200-d checkpoint.
- **First 200 d of the del_flux 0 fixed branch** (branch_compare.py; control = sweep days 9,010–9,950):

| metric | control (frozen) | fixed, days 10–200 |
|---|---|---|
| storage (W/m²) | +0.003 | **−1.17** |
| column heating (W/m²) | +0.178 | +0.185 |
| implied numerical sink (heating − storage) | 0.18 | **1.36** |
| global-mean T change at levels 10/20/39 | 0.000/0.000/+0.005 K | −0.07/−0.08/−0.04 K in 190 d |
| KE | 9.51 | 9.74 |
| jets (NH, 1 bar) | 17.5/35.7/56.7 | unchanged |
| polar cap EKE 70–85N | 1.42 | 1.79 (200-d mean, noisy) |
| AHT direct / implied (PW) | 4.09 / 3.93 | 4.46 / 3.93 |

- Interpretation:
  - Once the deadband is removed, the column cools at ~1.2 W/m². The real numerical sink is ~1.4 W/m², which matches the filters' KE loss (1.1–1.5 W/m²). The "0.15–0.2 W/m² sink" was an artefact of the frozen mean.
  - So --keheat (returning the KE as heat) is needed for a closed energy budget. The fix alone will let the model cool until the TOA rebalances against the sink.
  - The 2,000-d runs will show how far T(p) moves and whether jets, EKE and AHT shift.

## Branch results (2,000 d each, 2026-11-17)
- Control = sweep days 9,010–9,950 (frozen mean). a = branch days 10–950, b = days 1,010–1,950. Produced by branch_compare.py and vortex_census.py (last 1,000 d).
- Implied numerical sink = column heating − storage (W/m²):

| run | storage a / b | sink a / b | deep T (lev 39) trend | KE ctl → a → b | jets NH (b) | polar cap EKE 70–85N | AHT direct/implied peak (b) |
|---|---|---|---|---|---|---|---|
| 0 control | +0.003 | 0.18 (masked) | frozen | 9.51 | 17.5/35.7/56.7 | 1.42 | 4.09 / 3.93 |
| 0 fix | −1.14 / −1.08 | 1.35 / 1.34 | −0.18 K per 1,000 d | 9.47 → 9.02 | 17.5/34.3/55.3 | 1.71 | 4.10 / 3.94 |
| 0 fix+keheat | +0.24 / +0.24 | −0.06 / −0.06 | +0.06 / −0.02 K | 10.01 → 10.84 | 18.9/37.1/58.1 | 1.67 | 4.54 / 3.95 |
| −8 control | 0.000 | 0.20 (masked) | frozen | 7.59 | none | 0.76 | 0.84 / 0.68 |
| −8 fix | −1.07 / −0.99 | 1.33 / 1.32 | −0.16 K | 7.91 → 8.15 | none | 0.74 | 0.59 / 0.67 |
| −8 fix+keheat | +0.31 / +0.34 | −0.08 / −0.08 | +0.09 / +0.07 K | 8.15 → 8.77 | none | 0.75 | 0.66 / 0.67 |

- **Budget:** fix + keheat closes the global energy budget to 0.06–0.08 W/m² (it was 1.33 with the fix alone).
  - The frozen equilibria were not in balance: column heating is +0.18–0.26 W/m², so the keheat runs warm slowly (storage +0.24–0.34). They will drift until the TOA catches up.
  - With the fix alone the model loses 1.3 W/m² and cools at the deep levels at ~0.17 K per 1,000 d, with no sign of stopping.
- **T(p):** after 2,000 d, the global-mean T moves by ≤0.4 K at any level (the largest change is level 20 at −8, −0.44 K). Neither run has re-equilibrated; the deep radiative timescale is ≫ 2,000 d.
- **KE:** rises 14 % (0) and 16 % (−8) with keheat and is still rising. So the sweep's KE values carry a numerics uncertainty of at least 10–15 %.
- **Jets:** at 0, the jets move poleward by about one grid row (1.4°). −8 has no jets in any variant.
- **Polar cap EKE (70–85N, pole rows excluded):** 0: 1.42 → 1.67 (+18 %); −8: unchanged (0.75). The pole-row EKE is noisy (10–38 across runs), consistent with the known pole-row spike.
- **AHT: the regional closure does not improve, even though the global budget closes.**
  - RMS(direct − implied) across latitudes is unchanged in every variant: −8 control 0.59 PW, fix 0.55/0.52, keheat 0.58/0.58; 0 control 0.15, fix 0.14/0.14, keheat 0.12/0.15.
  - At −8 the keheat peaks agree (0.66 vs 0.67 PW), but that is a coincidence of peak values. **The handover's attribution of the −8 AHT mismatch to the filter KE sink is WITHDRAWN.**
  - "Implied" subtracts the global mean, so uniform storage cancels. Subtracting the zonal-mean storage (aht_storage_check.py; first/last snapshot of the window) does not help. At 0 keheat the implied value becomes 3.67 vs direct 4.54 PW, worse. That storage estimate is noisy (zonal range up to −2.5…+1 W/m²).
  - So the 0.6 PW gap at 0 keheat is unexplained. Open item.
- **Vortex census:**

| run | cyclones per hemisphere | anticyclones per hemisphere | median radius (km) |
|---|---|---|---|
| 0 control | 18.5 | 18.3 | 580 |
| 0 keheat | 17.1 | 18.1 | 610 / 599 |
| −8 control | 9.6 | 4.3 | 376 / 350 |
| −8 keheat | 9.3 | 5.1 | 376 / 343 |

  So the −8 cyclone preference and the size-vs-del_flux trend survive. **SUPERSEDED 2026-11-18 (polerow_diagnosis.md): the −8 cyclone preference is grid-scale noise (retracted); the size trend is ~25 %, not ×2. The polar-cap EKE values in this file use clipped u, v (the −8 values are ~2× too high).**
- **Verdict (tested: del_flux 0 and −8 only):**
  - The 0 and −8 behaviour survives at the qualitative level: the −8 cyclone preference, the vortex sizes, the absence of jets at −8, and the jet latitudes at 0 (within one grid row).
  - The quantitative values move by 10–20 %, and KE is still rising at 2,000 d, so that is a lower bound, not the equilibrium change.
  - The headline sweep effects need +4/+8: KE ×6, AHT 0.8 → 8.4 PW, and the last jet at 58/64/71°. They are large enough that they probably survive, but they are **untested**. +8 is the run whose deep T moved most under the deadband.
- **Validation:** the Isca comparison (T RMS 0.57 K etc.) compared a frozen-mean dinosaur against float64 Isca, so it must be redone.
  - The Isca-comparable config is fix-only if Isca's spectral damping does not return KE as heat (to be checked in Isca's source). The paper config is fix+keheat.
  - Proposal: revalidate fix-only against Isca, and show that fix+keheat differs from it only by the budget term.
- **Pole-row EKE at 0** rises in both fixed variants (10 → 22 with the fix, → 38 with keheat). Its cos-weight is about 0.02, so it doesn't drive the global KE. But (C) items 1 and 4 (top layer, pole-row spike) matter more now that T00 moves.
- **Cost:** the branches took 153–183 s per 50-d chunk. That is not caused by the fix: an unmodified run on the idle GPU (2026-11-17) also took 153–190 s, against 80 s when the sweep ran. Probably host-CPU contention (load ~50) on this small, dispatch-bound model; not confirmed. T170 stayed at 612 s per chunk, so T170 costs are unchanged (3.8 GPU-h per 1,000 d).
- **Recommendation:**
  - Branch rather than restart. Continue the T170 −8 5,000-d checkpoint and the five T85 sweep end states with --t00_offset --keheat; the dynamics are already spun up. The deep T needs ≫ 2,000 d to re-equilibrate either way.
  - Before relaunching T170 in that config, do the pole-row and top-layer work, (C) items 1 and 4, or decide explicitly to defer them.

## +4/+8 fix+keheat branches (2,000 d each, finished 2026-11-17 17:10; analysed the same way as 0/−8)
- Driver run_keheat_branches_pos.sh. Windows as above (control = sweep days 9,010–9,950; a = 10–950; b = 1,010–1,950). Census = last 1,000 d.

| run | storage a / b (W/m²) | KE ctl → a → b | NH 1-bar jets (b) | polar cap EKE 70–85N | AHT direct/implied peak (b) | RMS(dir−impl) PW |
|---|---|---|---|---|---|---|
| +4 control | −0.15 | 31.64 | 17.5/41.3/63.7 | 1.82 | 6.09 / 6.17 | 0.37 |
| +4 fix+keheat | +0.22 / +0.21 | 32.41 → 33.49 | 18.9/42.7/66.5 | 1.95 → 2.01 | 6.21 / 6.18 | 0.25 / 0.24 |
| +8 control | −0.23 | 59.12 | 18.9/46.9/70.7 | 5.04 | 8.59 / 8.39 | 0.50 |
| +8 fix+keheat | +0.19 / +0.17 | 60.74 → 62.35 | 20.3/48.3/74.9 | 5.47 → 5.71 | 8.33 / 8.39 | 0.36 / 0.43 |

| census (1 bar, last 1,000 d) | cyclones per hemisphere | anticyclones per hemisphere | median radius cyc/anti (km) |
|---|---|---|---|
| +4 control / keheat | 16.9 / 17.1 | 17.0 / 16.3 | 669/672 → 629/679 |
| +8 control / keheat | 15.2 / 15.4 | 13.9 / 13.6 | 689/685 → 713/730 |

- **KE** rises 6 % (+4 and +8), less than at 0/−8 (14–16 %), and is still rising. The KE ratio between +8 and 0 is ×5.8 with keheat (62.35/10.84), against ×6.2 in the control, so the "KE ×6" headline survives.
- **AHT:** the peak changes by ≤3 %, so the 0.7 → 8.3 PW range from −8 to +8 survives. The regional closure is slightly better than in the control (RMS 0.37 → 0.24 at +4, 0.50 → 0.36/0.43 at +8).
- **Last jet: the least robust metric.** It moves poleward by 2.8° at +4 (2 grid rows) and 4.2° at +8 (3 rows). At +8 it is still moving between windows a and b (72.1 → 74.9). With keheat the last-jet latitudes are 58/66/75° for 0/+4/+8, against 57/64/71° in the control. The trend with del_flux survives and gets stronger, but the absolute latitudes are not converged.
- **Polar cap EKE:** +10 % (+4) and +13 % (+8), still rising. The ordering across del_flux is unchanged.
- **T(p):** ≤0.7 K change at any level. Level 10 cools by 0.5–0.7 K per 1,000 d and hasn't stopped. Deep T is not re-equilibrated (same as 0/−8).
- **Census:** the counts are unchanged; radii change by ≤6 %.
- **Verdict (all five del_flux values tested now):** every qualitative sweep result survives fix+keheat. Quantities move 3–20 % in 2,000 d and are not yet converged. The last-jet latitude at large del_flux is the one to watch in the long rerun.
