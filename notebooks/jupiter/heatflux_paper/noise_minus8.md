# del_flux −8 grid-scale noise: diagnosis (2026-11-18, CPU only)
Scripts: noise_source.py (per-term variance budget in n = 81–85 from a checkpoint; GN=86 for the cubic grid), noise_vs_stability.py, aht_clipfalse.py, near_truncation_enstrophy.py.

## What it is
- **A spike in the last 5 total wavenumbers.** Vorticity variance at levels 20/30/39, mean of the last 10 snapshots (fix+keheat branches):

| run | n = 81–85 | n = 70–80 | n = 41–69 | n = 1–40 |
|---|---|---|---|---|
| −8, lev 30 | 8.8e-11 | 5.7e-12 | 1.6e-11 | 4.1e-11 |
| 0, lev 30 | 2.5e-11 | 4.0e-11 | 1.1e-10 | 1.4e-10 |
| +8, lev 30 | 6.7e-12 | 2.5e-11 | 1.7e-10 | 5.1e-10 |

  - At −8 the top band holds 6–17× the variance of n = 70–80 (levels 20/30/39), and it is steady across snapshots (±10 %).
  - At 0 and +8 the spectrum tails off normally.
  - The absolute top-band variance falls with del_flux: −8 is 3.5× the 0 run and 13× the +8 run at level 30.
  - So −8 has both MORE grid-scale noise and LESS large-scale signal (n ≤ 40 is 3–19× weaker than at 0).
- It is in ζ and δ (δ: 78–94 % of variance in n = 81–85 at levels 20–39), **not in T** (≤ 0.6 %). It spans all m and is roughly uniform in latitude (not polar).

## What it is not
- **Not convection, radiation, drag or sponge.** Their production in n = 81–85 is ~0. The only source is the explicit dynamics: +1.8/day per unit variance, balanced by the vorticity filter at −1.8/day. That balance holds in every run and must hold in any steady state, so it doesn't identify the mechanism.
- **Not aliasing.** The production in the top band is unchanged to three digits when the tendencies are evaluated on the cubic 344×172 grid (GN=86) instead of 256×128.
- **Not a neutral-stratification effect.** At 1 bar both −8 and 0 are neutral to slightly unstable at all latitudes (−dlnθ/dlnp ≈ −0.001 to −0.005). The grid-scale ζ isn't concentrated where the two runs differ.
- **Not the clip artefact.**

## Per-wavenumber structure: a truncation-boundary mode, not spectral blocking
- Variance per n relative to the n = 70–80 mean, last 10 snapshots, level 30:
  - −8 ζ: n = 82 30×, n = 84 140×; odd n = 81/83/85 0.2×.
  - −8 δ: n = 83 21×, n = 85 300×; even n 0.2–0.3×.
  - 0 run, same pattern but weak: ζ n = 84 3.8×, δ n = 85 18×.
  - n = 86 (the padding row) is empty.
- So it is a coupled ζ_n / δ_{n+1} pattern locked to the last two pairs: even-n ζ with odd-n δ, alternating already from n ≈ 74 at −8.
- Blocking would fill the top wavenumbers smoothly. This parity-locked pair at the edge points to **how the truncation boundary is handled**.
  - For example, the Coriolis/advection coupling of ζ_84 ↔ δ_85 ↔ ζ_86 is incomplete because n = 86 is clipped.
  - It is not about filter strength. A stronger del⁴ or del⁸ might only hide it.
- It persists at T170 (35 % of the top-band ζ variance), so it is a property of the truncation edge, not of resolution.
- Why −8 most is not established. The weak large-scale flow there leaves the edge mode dominant.
- The comparison with Isca's damping is dropped. Isca's exponential-cutoff filter is a different shape, and the reference-run namelist wasn't checked.

## Top level (bears on (C) item 1): SUGGESTIVE of item 1, not proven
- Level 0 has 10–35 % of its ζ variance in n = 81–85 in every run, at a roughly run-independent absolute level (1.8–3.6e-8).
- Its dynamics production rate is about twice that of every other level (3.4 vs 1.7–1.8/day).
- Level 5 is also inside the sponge (sponge −0.75/day) but has only 0.1–0.4 % in the top band. So the noise is specific to level 0, not to the sponge layer.
- A run-independent, level-0-only source is what a grid-geometry problem like the 8.4× thick top layer would give. This adds to the existing item-1 evidence (θ-inconsistency, polar top zigzag, Isca-IC collapse).
- **Proposal:** do item 1 (SB81-consistent top as in Isca: α₁ = 1, p_full(1) = p_half(2)/e, log-mean full levels; NOT ln 2).
  - Cost: 1–2 days of code and CPU tests, plus a ~2 GPU-h 2k-d branch.
  - Pass if level-0 top-band noise and the polar top-T zigzag go away and the 1-bar metrics are unchanged.

## −8 AHT gap with clip=False winds (aht_clipfalse.py, days 1,010–1,950)
- −8 RMS(direct − implied) is 0.578 PW with the saved winds and 0.565 with clip=False; 0 is 0.153 and 0.152.
- **The clip doesn't explain the gap.** Still open. A candidate (untested): 10-d snapshot sampling of a weak, noisy transport.

## Proposed next step for the edge mode (CPU first, then GPU)
1. CPU, ~0.5 d: find where the ζ_n ↔ δ_{n+1} coupling at the truncation edge loses closure.
   - Check how the explicit tendencies treat n = 85/86: clip_wavenumbers in the tendencies and the vector inversion.
   - Compare the top-band production with the explicit tendencies clipped at n ≤ 84 against unclipped, from the −8 checkpoint.
2. GPU, ~1 GPU-h: a 300-d branch of −8 and 0 with the candidate fix. For example, zero the top one or two total wavenumbers of the state each step (a sharp spectral cutoff); or a stronger filter only if step 1 finds nothing.
   - Pass criteria: the per-n spectrum has no even/odd spike at n = 81–85, and KE, AHT, polar-cap EKE (clip=False) and the n ≤ 60 census change by less than the 300-d variability.
   - --isca_filter exists, but it replaces keheat, so use it only for the spectral-shape check.

## (a) Edge-mode diagnosis and filter test (2026-11-18, director-approved; ~1.4 GPU-h used)
### Is it upstream dinosaur? NOT as a linear dycore bug
- edge_integrate.py: upstream PrimitiveEquations + imex_rk_sil3 only (no physics, no filter), from a horizontally uniform resting atmosphere plus 1e-3 × the −8 edge pattern (n ≥ 81).
  - Over 8 days the band KE oscillates (0.99–1.39× its start) and band ζ² stays 1.00 ± 0.03. **The edge is neutral about rest.** No minimal upstream reproducer exists.
  - The instantaneous "production" in noise_source.py / edge_linear.py (+1.8/day ζ, +27/day δ, even about rest) is fast gravity-wave exchange. **Single-snapshot budgets can't identify the source; disregard them as source evidence.**
- Regrowth twin (GPU, full model, 10 d): start A = −8 fix+keheat end state; start B = the same with n ≥ 81 zeroed. regrow_analysis.py, level 30, normalised by A:
  - The non-mode edge (odd-n ζ, even-n δ) refills to ~0.4 within a day.
  - **The mode (even-n ζ, odd-n δ) regrows exponentially from 0.02**, at ~0.25–0.3/day (e-folding 3.5–4 d): ζ-even 0.06 (day 1) → 0.10 (day 4) → 0.24 (day 8) → 0.43 (day 10).
  - So it's a slow instability of the edge modes about the −8 flow.
- Component switches (edge_regrow_driver.py, plain per-field filter, ζ-even at day 7):
  - all 0.24; dyn+rad+conv 0.23; dyn+rad 0.18; dyn+conv 0.13; dyn+drag+sponge 0.13; dyn only 0.12.
  - It grows with the dynamics alone (needs the flow). Radiation (and radiation + convection) roughly doubles the growth.
  - The physics put no variance into the edge directly (≈0 snapshot production in T), so they act by keeping the flow forced.
  - keheat and t00_offset are excluded: the pre-fix sweep had the same 59 %.
- **Verdict:** a flow-dependent instability of parity-locked edge modes in the upstream dycore with our (weak, del⁴ 12 h) vorticity filter. Upstream's usual configs use a strong exponential filter at the edge. Nothing clean to report upstream.

### Filter test: candidate vor del⁸ τ = 3 h (--vor_order 4 --vor_tau_h 3), fix+keheat, 300 d, −8 and 0, vs control
Run dirs: /disca/share/sit204/dinosaur_runs/edgetest. h1/h2 = days 0–150 / 150–300.

| run | KE h1/h2 | polar cap EKE h1/h2 | AHT direct (implied) h1/h2 | census n ≤ 60 cyc/anti, radius | ζ frac n81–85 | ζ n=84, δ n=85 (× n70–80) |
|---|---|---|---|---|---|---|
| −8 ctl | 8.53/8.57 | 0.38/0.40 | 0.66/0.77 (0.67) | 12.1/10.9, 628/598 | 0.61 | 140×, 300× |
| −8 vf | 8.57/8.10 | 0.43/0.44 | 0.47/0.52 (0.65) | 10.1/8.8, 647/654 | 0.14 | 25×, 69× |
| 0 ctl | 10.95/11.04 | 1.45/2.17 | 4.48/4.35 (3.95) | 16.5/17.6, 712/693 | 0.085 | 4.4×, 20× |
| 0 vf | 12.83/13.65 | 3.38/2.34 | 3.80/3.65 (3.95) | 12.8/13.3, 771/786 | 0.027 | 2.5×, 12× |

- **FAILS both pass criteria.** The spike is reduced but not gone at −8 (parity spikes remain).
- At 0 the large scale moves beyond variability: KE +16–24 %, vortex count −22 %, size +10 %, direct AHT −0.7 PW. del⁸ 3 h is weaker than del⁴ 12 h below n ≈ 60, so the resolved flow responds. **Not adopted.**
- New: the direct-minus-implied AHT gap shrinks or reverses with the edge filter in both runs (−8: 0.66–0.77 → 0.47–0.52 vs 0.65 implied; 0: 4.4 → 3.7 vs 3.95). **The direct AHT is sensitive to the edge noise.** Part of the unexplained gap is numerical.
- Implication for the paper: KE, polar EKE, vortex counts and direct AHT at T85 carry a filter-choice sensitivity of ~10–25 % (at 0). Jets are robust (identical in every run).

### Options (none applied)
1. A sharp exponential-cutoff filter acting only above n ≈ 75 for ζ and δ, inside the keheat KE→heat return, leaving n < 75 untouched. This targets the edge without changing the resolved range. ~0.5 d code + ~1 GPU-h test, same criteria.
2. Accept the edge mode and report filter sensitivity. Use the n ≤ 60-filtered census and implied AHT, and state a filter-choice uncertainty.
