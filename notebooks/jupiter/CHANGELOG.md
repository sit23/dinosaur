# Jupiter-config changelog (dinosaur, greyrad branches)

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
