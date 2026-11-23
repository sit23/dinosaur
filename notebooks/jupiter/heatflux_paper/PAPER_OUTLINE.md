# PAPER_OUTLINE — Jupiter internal heat flux and observable polar dynamics

Living outline (worker greyrad). Journal, authorship and the final experiment
matrix are Stephen's call. Nothing is submitted, pushed or shared without him.

## Working title
How the latitudinal structure of Jupiter's internal heat flux shapes its
observable polar dynamics: eddy-resolving simulations with a GPU spectral GCM

## Pitch
Jupiter's internal heat flux probably varies with latitude, but its
structure is unconstrained. Juno now resolves the polar regions: a turbulent
polar cap, the latitude where banded jets give way, and long-lived polar
cyclones. We ask which of these observables the heat-flux structure
controls, and by how much. We run a GPU spectral GCM (dinosaur, JAX) at real
Jupiter parameters and at resolutions that resolve the polar deformation
radius, sweeping equator-enhanced to pole-enhanced flux profiles. The answer
gives a way to constrain the deep heat flux from cloud-level observations.
Secondary contributions: a validated, open GPU giant-planet GCM setup, and
(if Laura's DiRAC Isca twin happens) a two-model check of every result.

Suggested journals (Stephen decides): Icarus, JGR Planets, PSJ; model-description
material could split into GMD.

## Sections
1. Introduction: heat-flux structure (theory/constraints), Juno polar observations, why resolution matters near the pole.
2. Model: dinosaur dycore; grey two-stream radiation (Schneider & Liu), dry convection, near-surface drag; vertical grid; real-Jupiter configuration; heat-flux profiles (Isca `delta_int_flux` Legendre form plus 1–2 alternatives).
3. Validation against Isca (T85, reduced-radius Jupiter): column RCE, 3D thermal state, circulation; spin-up lessons.
4. Resolution requirement and experiment design (Stage 0).
5. Results: jets and last-jet latitude; polar-cap size and polar turbulence; polar cyclones; superrotation and equator-pole brightness-temperature contrast; emitted flux pattern.
6. Mechanism: where the flux deposits energy vs polar deformation and Rhines scales.
7. Discussion: observational constraints; caveats (grey radiation, dry, shallow 3-bar lid, resolution).

## Figures
| # | figure | status |
|---|---|---|
| 1 | heat-flux profiles used, and the observables defined on a schematic | ❌ |
| 2 | column RCE: dinosaur vs Isca (radiation-only and with convection) | ✅ (column notebook sections 12–14; needs a paper version) |
| 3 | 3D T85 validation: global-mean T(p), zonal-mean T/u, KE vs Isca | 🟡 (section 15a done; 25k/40k comparison running) |
| 4 | spin-up: 288 K start vs spun-up start (trajectory, TOA balance) | 🟡 (section 15; paper version needed) |
| 5 | resolution: length scales vs grid spacing; cost vs resolution | 🟡 (Stage 0 draft; benchmarks pending) |
| 6 | zonal-mean u and last-jet latitude vs heat-flux profile | ❌ (Stage 2/3) |
| 7 | polar-cap size and polar eddy KE / enstrophy vs profile | ❌ |
| 8 | polar vorticity snapshots: cyclones present/absent vs profile | ❌ |
| 9 | brightness-T / emitted-flux latitude profile vs profile | ❌ |
| 10 | mechanism: energy-deposition latitude vs L_d and Rhines scale | ❌ |

## Missing to submit
- Stage 1: finish T85 validation against the plan's acceptance criteria (KE within 20 %, jet latitudes and speeds); decide the Isca-equivalent dissipation (sponge, vertical diffusion) and fix the diffusion top-grid mismatch.
- Stage 0: measured cost table; Stephen's compute decision (one A40 vs multi-GPU / external).
- Stage 2: real-Jupiter configuration, del_flux sweep at T85/T170 (also provides spin-up states).
- Stage 3: eddy-resolving runs (T340+).
- Diagnostics for every observable, written against plain netCDF (CF-ish names: lat, lon, pfull, time; u, v, temp, ps), so the same scripts run on Isca/DiRAC output.
- Text: methods/validation first.

## Top 3 reviewer risks
1. **Resolution.** "Polar cyclones / polar turbulence are not resolved." Mitigation: resolve the model's own polar L_d by several grid points (T340+), show convergence between two resolutions, and frame cyclones honestly if only marginally resolved.
2. **Model physics too simple.** Grey radiation, dry convection, no moist convection, shallow 3-bar domain with a bottom heat flux: "is the heat-flux signal robust?" Mitigation: run it as a controlled sensitivity study; validate against Isca (and the Isca twin, if it runs); test sensitivity to the lid and to dissipation.
3. **Spin-up / dissipation artefacts.** We have already seen spin-up dominate an apparent 10 K bias, and dissipation choices (sponge, drag) change the circulation. Mitigation: documented spin-up protocol with drift and TOA-balance criteria for every run; a dissipation sensitivity test.

## NEW SECTION (Stephen, 2026-11-20): the magnitude of Jupiter's internal heat flux
- Our runs use a global-mean internal flux of 5.7 W/m² (the Isca reference value; Voyager-era estimates are ~5.4, from memory and not checked). Li et al. (2018, Nat. Comms 9, 3709; Cassini multi-instrument) found 7.485 W/m², with Bond albedo 0.503.
- Planned: one run at 7.5 W/m² (del_flux 0, then possibly the del_flux end-members), in the final sweep config. Compare the observables (jets, polar-cap EKE, polar vortices, AHT) with 5.7. That shows how much the conclusions depend on the flux MAGNITUDE vs its latitudinal STRUCTURE.
- Waiting on: the paper PDF (requested) and the final config (sweep held).

## METHODS / MODEL-VALIDATION SECTION STRUCTURE (Stephen D52, 2026-11-23). Headings only; D51: no wording or numbers until the checks are further along
1. Dynamical core and numerics (dinosaur: spectral, IMEX-RK, float32 + t00 offset; hybrid SB81 vertical core; high-wavenumber filter; option-A energy return; sponge and bottom drag local heating).
2. Step 1, dry dynamics: Lian & Showman (2008) Newtonian relaxation vs Isca. Summer 2026 mean-flow comparison, plus the like-for-like eddy-KE recheck (ls_recheck/, pre-registered). If needed, Held–Suarez KE.
3. Step 2, radiative–convective columns: dinosaur single-column grey radiation + dry convection vs Isca columns (column_model_results_log).
4. Step 3, full 3D grey-radiation small-Jupiter vs Isca drag_full: thermal structure, polar top (hybrid core), mean flow, and eddy KE with consistent averaging (time-mean of u² vs KE of the time-mean flow).
5. Known differences and sensitivities (high-wavenumber filter, vertical diffusion, energy fixers) and how they bound the paper's claims.
