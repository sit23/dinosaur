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
