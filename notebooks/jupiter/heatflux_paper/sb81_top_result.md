# (C) item 1: SB81 top via upstream's hybrid core (branch greyrad-sb81, LOCAL ONLY, 2026-11-18)
## Summary for Stephen
1. **What breaks with sigma:** dinosaur's sigma core (Durran-style vertical scheme on arithmetic-mean σ centres) is not θ-consistent on our thick top layer (8.4× the next).
   - From Isca's IC, the polar top collapses: level 0 goes to −589 K and the run is NaN by day 3.75, with dynamics + sponge only.
   - In equilibrium the same cause gives a level-0/1 zigzag (113/137 K vs Isca 132/126).
2. **What SB81 fixes:** upstream dinosaur's Simmons–Burridge hybrid core, run with a = 0 (pure σ), has exactly Isca's top: α₁ = 1, p_full(1) = p_half(2)/e (not ln 2).
   - From the same IC it is smooth, with no zigzag; the polar top warms 104 → 141 K towards Isca's 126–132 K.
3. **What the upstream move entails:**
   - We'd need upstream/main (2026-11-02): semi-Lagrangian advection, reorganised notebooks, many hybrid fixes, and a netCDF attribute fix on our side.
   - Our sigma equations are unchanged (CPU tendencies bit-identical).
   - GPU float32 matmuls use a different but equally accurate algorithm, so runs are no longer bit-reproducible against existing ones.
4. **Cost:**
   - Physics on SB81 full levels, wiring and regression: ~1 d + ~1 GPU-h. Being prepared on the local branch greyrad-sb81.
   - Isca revalidation from scratch: ~27k d at T85, ~12 GPU-h.
   - The merge into jupiter-gpu is yours.
5. **Consequence:** the full-level pressures change at every level, so the validated baseline changes. That's consistent with D17 (reruns from scratch).

## Isca's actual top (press_and_geopot.F90)
- α₁ = 1 with p_full(1) = p_half(2)/e (ln_top_level_factor = −1), not SB81's ln 2.
- T vertical advection: second_centered (default; the drag_full run doesn't override it).
- Damping in drag_full: exponential_cutoff, order 4, τ = 7,200 s, cutoff n = 60.

## Route taken
- Upstream dinosaur's PrimitiveEquationsHybrid (Simmons–Burridge, mass-flux vertical advection) with HybridCoordinates.from_sigma_levels (a = 0, b = σ). This required merging upstream/main (abb081f, 2026-11-02) into greyrad-sb81. The merge was clean.
- **The hybrid top equals Isca's.** With a = 0, α₁ = 1, and the clamped top ln-ratio is multiplied by zero in every use (geopotential j > k; implicit heating p_strict row 0; ω/p cumulative above level 0; vertical weights × b_top = 0). No patch needed.
- reference_surface_pressure must be set to P0 = 3 bar (the default is 1 atm).
- One compatibility fix for the newer upstream: trajectory_to_xarray drops None-valued attrs (basis_as_jax_arrays).

## Merge regression (sigma core, production config)
- Upstream's own test suite fails the stationarity tests for BOTH cores in this environment (JAX 0.11.1), on unmerged production code too, and also with x64. So it is an environment issue and can't be used as a gate.
- The CPU dynamics tendencies at the −8 checkpoint are **bit-identical** between greyrad-keheat and greyrad-sb81 (explicit and implicit).
- The 20-d T85 −8 GPU regression is NOT bit-identical: ζ max diff 20 % of max, u up to 1.5 m/s. This is consistent with upstream f7f6d5b swapping Precision.HIGHEST for BF16_X6 dot emulation, which changes GPU roundoff and then grows chaotically.
- **So the merge changes reproducibility, not the equations.** It's still a production change: results aren't bit-reproducible against existing runs.
- Upstream's sigma sparse-path fix (4ca3e08) doesn't affect production, which uses the dense/split path with no mesh.

## Discriminating test: Isca IC, dt 5 min, 5 d (sb81_top_test.py, sb81_top_analysis.py)
Polar (|lat| > 85) top T (K), min–max:

| core / set | day 0.25 lev0 / lev1 | day 1.75 | day 2.75 | day 3.25 | outcome |
|---|---|---|---|---|---|
| sigma, dyn+sponge | 84–93 / 133–141 | 57–85 / 184–206 | 10–92 / 199–282 | −589–290 / 150–938 | NaN by 3.75 d |
| sigma, full physics | same | same | 8–93 / 199–283 | −1085–483 | NaN by 3.75 d |
| hybrid, dyn+sponge | 104–106 / 103–105 | 124 / 123–124 | 131 / 131 | 134 / 134 | smooth; 141 K at 4.75 d |
| hybrid, full physics | identical to dyn+sponge to 0.1 K | | | | smooth |

- **Verdict:**
  - The Isca-IC start-up collapse and the level-0/1 zigzag come from the sigma core's vertical discretisation on the thick top layer. They need only the dynamics and the sponge; physics are irrelevant over 5 d.
  - The SB81 (Isca-like) hybrid core removes both. Levels 0 and 1 stay together and warm towards Isca's 126–132 K.
- **Limitation of this test:** the physics were built on sigma coordinates (exact interfaces with a = 0; the full-level pressures differ from SB81's). It doesn't matter over 5 d here, but production needs the physics on SB81 full levels.

## Cost to adopt (proposal, not done)
1. Physics adapter so that radiation, convection, drag, sponge and vdiff use SB81 full-level pressures: ~0.5–1 d.
2. run_t85 `--core hybrid` wiring, keheat/t00_offset check, regression tests: ~0.5 d plus ~1 GPU-h.
3. Revalidation against Isca from scratch (D17): ~27,000 d at T85, ~12 GPU-h.
- The merge also brings the new upstream (semi-Lagrangian, notebooks reorganised). Stephen merges into jupiter-gpu.

## Ready-to-adopt wiring (2026-11-18, greyrad-sb81, local)
- `run_t85_smallJ_validated.py --core hybrid`:
  - The dycore becomes PrimitiveEquationsHybrid (a = 0, reference_surface_pressure = 3 bar).
  - The coordinates become `jgu.SB81SigmaCoordinates`, whose `centers` = Isca's SB81 full levels (`jgu.sb81_full_sigma`). They match Isca's pfull from the IC file to 1e-14; the old arithmetic centres were off by up to 36 % at the top.
  - Convection (p_full) and the drag σ-ramp now see SB81 full levels. Radiation and vdiff use interfaces only, so they're unchanged.
  - The sponge uses the SB81 full levels in hybrid mode and keeps the legacy log-mean levels in sigma mode.
  - Run names get `_sb81`. `--core sigma` (the default) leaves the validated setup untouched.
- **GPU regression (20 d each):**
  - Hybrid + keheat + t00_offset from the Isca IC: stable, no NaN. Polar top T 113 → 141 → 128–146 K.
    - The interior spins up strongly (zonal-mean u up to 80 m/s, local 300 m/s at ~0.37 bar by day 17) from the zonal-mean-T IC at rest. That's a start-up transient, not at the top.
    - The validated runs start from the global-mean IC (--ic gm).
  - Hybrid restart from the sigma −8 fix+keheat checkpoint: works and stays stable.
    - KE is 10.7 vs 8.6 (sigma) after 20 d, mostly at levels 1–2 (zonal-mean 12–13 m/s), as the top adjusts. Polar top 123 vs 107 K, moving towards Isca's 126–132 K.
    - Deep T is unchanged (234.7 K).
  - Cost: hybrid 110 s per 20 d vs sigma 108 s. Same speed.
- **Reproducibility caveat:**
  - The merged upstream code is run-to-run NON-deterministic on the A40: two identical sigma runs differ by ~2e-4 in ζ after 20 d. Production before the merge was bit-reproducible.
  - XLA_FLAGS=--xla_gpu_deterministic_ops=true does not compile with upstream's BF16_X6 dot algorithm (no GEMM config). Not pursued; flag for Stephen.
- **Not done:** the Isca revalidation from scratch (~27k d at T85, ~12 GPU-h), awaiting Stephen's decision.
