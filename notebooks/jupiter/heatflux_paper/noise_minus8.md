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

## Interpretation (hypothesis)
- Spectral blocking: the enstrophy cascade reaches the truncation and piles up because the vorticity filter (del⁴, τ = 12 h at n = 86, about 1.6–2/day across n = 81–85) is too weak there for the −8 flow.
- It persists at T170 (35 % in the top band), so it isn't a resolution effect but a filter-to-cascade ratio.
- For comparison, Isca's filter in the reference run is τ = 2 h at the truncation (--isca_filter: exponential, cutoff 60/85, 7,200 s). That is about 6× stronger, so this is also a dinosaur-vs-Isca validation difference.
- Why −8 most: the weak large-scale flow leaves little variance in the resolved range. The noise floor is set by the filter–cascade balance, and it is higher at −8. The exact reason is not established.

## Top level (bears on (C) item 1)
- The absolute top-level (level 0) noise is about the same in every run: n = 81–85 ζ variance 1.8–3.6e-8 for −8/0/+4/+8.
- The fraction differs only because the signal differs. The budget there is dynamics +3.4/day, balanced by the sponge (−1.7) and the filter (−1.8).
- So it's a run-independent floor in the sponge layer. **It does not point to item 1**: the thick-top-layer evidence is unchanged and item 1 stays deferrable on this evidence.

## −8 AHT gap with clip=False winds (aht_clipfalse.py, days 1,010–1,950)
- −8 RMS(direct − implied) is 0.578 PW with the saved winds and 0.565 with clip=False; 0 is 0.153 and 0.152.
- **The clip doesn't explain the gap.** Still open. A candidate (untested): 10-d snapshot sampling of a weak, noisy transport.

## Proposed test (GPU, ~1 GPU-h, needs a small code change: --vor_tau/--div_tau/--filter_order flags)
- Branch −8 and 0 (fix+keheat end states) for 300 d with a stronger vorticity/divergence filter at the truncation. Either τ = 3 h, or del⁸ with the same τ, which acts more narrowly on the top band.
- Pass criteria:
  - The n = 81–85 spike is gone (the top band falls below n = 70–80).
  - The large-scale metrics (KE, AHT, polar-cap EKE with clip=False, census at n ≤ 60) change by less than the 300-d variability.
- If both pass, use that filter for the reruns. If the large scale changes, the −8 results depend on the filter, and that becomes a paper caveat.
