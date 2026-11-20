# Jupiter-config changelog (dinosaur, greyrad branches)

## 2026-11-19: uniform (Isca-style) return of the filter KE loss (greyrad-sb81, 4274162)
- New run_t85_smallJ_validated.py flag `--keheat_uniform` (with `--keheat`): the KE removed by the vor/div filter is returned as ONE globally uniform T increment, c = <dKE>_mass / cp (Isca do_energy_correction form), instead of locally. Run names get `_keheatU`.
- jupiter_gcm_utils: ke_conserving_vor_div_step_filter(uniform_dsigma=...), run_integration_chunked(ke_return='local'|'uniform'). The checkpoint config records ke_return only when it is 'uniform', so older checkpoints still resume.
- Results: heatflux_paper/sb81_revalidation.md (Test 4).

## 2026-11-18/19: hybrid SB81 core (greyrad-sb81, 1d52f59; adopted by Stephen 18 Nov)
- `--core hybrid`: upstream PrimitiveEquationsHybrid with a = 0 (Isca top, alpha_1 = 1). Physics and sponge on SB81SigmaCoordinates (Isca full levels). Run names get `_sb81`. Base merged with upstream/main abb081f (GPU run-to-run nondeterministic).
- `--isca_filter` is numerically unstable with this setup (eddy KE runaway); don't use it.

## 2026-11-18: u, v output and vertical-diffusion winds use clip=False (greyrad-keheat)
- `notebooks/jupiter/jupiter_gcm_utils.py` `trajectory_to_xarray`: `vor_div_to_uv_nodal(..., clip=False)`.
  - The default `clip=True` dropped the n = L+1 part of u cos φ. That gave a spurious EKE spike on the pole-most rows (×156 at T85 del_flux −8).
  - **Output only**: the dynamics, drag, sponge and keheat already use clip=False.
  - Data written before this date: recompute u, v (and EKE) from the saved ζ, δ with clip=False.
- `dinosaur/vertical_diffusion.py` (`vor_div_to_uv_nodal` in the shear calculation): clip=False. This changes model results **only for runs with --vdiff**, which is not in the validated config. It removes a spurious pole-row shear from the Richardson number (likely related to the pole-row heat-diffusion instability, (C) item 3; untested).
- Regression test: T85, del_flux −8, fix+keheat checkpoint, 20 d on the GPU, before and after the change.
  - vorticity, divergence, temperature outputs and all checkpoint arrays are bit-identical.
  - u, v and total_kinetic_energy change (pole-row EKE at 1 bar: 29.4 → 0.46 J/kg).
  - log_surface_pressure (and so surface_pressure) output differs by ≤5e-5, about 1e-6 relative. Both versions are within 3–5e-5 of an exact float64 transform of the identical checkpoint, so it's float32 roundoff from a re-fused output graph, not a state change.
- Details: `heatflux_paper/polerow_diagnosis.md`.
