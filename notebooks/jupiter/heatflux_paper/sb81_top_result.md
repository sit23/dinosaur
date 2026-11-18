# (C) item 1: SB81 top via upstream's hybrid core (branch greyrad-sb81, LOCAL ONLY, 2026-11-18)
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
