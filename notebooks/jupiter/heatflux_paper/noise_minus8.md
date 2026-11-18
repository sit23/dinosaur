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
- **Proposal:** do item 1 (SB81-consistent top: α₁ = ln 2, log-mean full levels).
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
