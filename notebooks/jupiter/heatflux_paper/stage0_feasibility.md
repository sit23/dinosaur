# Stage 0: resolution requirement and compute cost (heat-flux paper)

Draft, 2026-11-05. Real Jupiter parameters as in dinosaur's defaults:
a = 71,492 km, Ω = 1.7585e-4 s⁻¹, g = 22.88 m s⁻². "Days" are 86,400 s
(1,000 days ≈ 2,400 Jupiter rotations).

## 1. Length scales that have to be resolved

| scale | value | source |
|---|---|---|
| deformation radius L_d, mid-latitudes | ~1,500–3,000 km | shallow-water / observational literature (e.g. Hyder et al. 2022 cite > 1,500 km at low latitudes) |
| deformation radius L_d, polar | 350–1,300 km (depends on assumed stratification) | PNAS 2025, fit to observed polar-cyclone drift |
| Rhines scale π√(2U/β), 30–75° | ~14,000–15,000 km (~11–12° latitude) | U = 50–15 m s⁻¹; matches observed jet spacing |
| Rhines scale near the pole (85°) | ~21,000 km; β → 0, so the jet regime ends | same formula, U = 10 m s⁻¹ |
| polar circumpolar cyclones | several thousand km across | Juno (Adriani et al. 2018) |

What matters for the model is **its own** L_d, set by the grey-radiation
stratification, not the observed one. It will be diagnosed from the
first real-Jupiter T85 run (Stage 2). The table above is the target range.

## 2. What each resolution resolves

| T | grid (lon × lat) | Δx grid (km) | smallest resolved half-wavelength πa/n (km) | grid points per 1,000 km |
|---|---|---|---|---|
| 85 | 256 × 128 | 1,755 | 2,640 | 0.6 |
| 170 | 512 × 256 | 877 | 1,320 | 1.1 |
| 213 | 640 × 320 | 702 | 1,050 | 1.4 |
| 340 | 1,024 × 512 | 439 | 660 | 2.3 |
| 426 | 1,280 × 640 | 351 | 530 | 2.8 |
| 682 | 2,048 × 1,024 | 219 | 330 | 4.6 |

Literature resolutions for comparison:
- Schneider & Liu (2009), Jupiter jets and superrotation: T213 (640 × 320).
- Young, Read & Wang (2019) Jupiter GCM: 0.7°, chosen to resolve the first baroclinic deformation radius.
- DYNAMICO-giant (Boissinot, Spiga et al.): 0.5° (~ T256-equivalent) for Jupiter and Saturn.
- Polar-cyclone shallow-water studies: Δx = 150 km (Brueshaber et al. 2019, 512²) to 75 km (Hyder et al. 2022, 1024²) over a polar cap. Coherent polar cyclones formed for L_d ≳ 1,250–1,500 km; at L_d = 750 km the polar flow became incoherent.

**Reading for this paper:**
- Jets and the latitude of the last jet (set by the Rhines scale, ~11–12°): T170–T213 is adequate, as in the literature.
- Polar turbulence and polar-cap size: need the polar L_d resolved by a few grid points. For L_d ~ 1,000 km that means Δx ≲ 300–450 km: **T340 is the minimum, T426 better.**
- Polar cyclones: the shallow-water studies resolved L_d with ~10 points. Even if the model's polar L_d is at the upper end (~1,500 km), a global spectral model needs ~T426–T682. At T682 one A40 is not enough (§4). An option is to treat cyclones as a T340/T426 "does it happen at all" question, flagged as resolution-limited.

## 3. Spin-up strategy

At small-Jupiter T85 the thermal state needed ~13,000 days to e-fold from
a bad start. From a column-RCE start it was in balance immediately
(Stage 1 run). The circulation took longer: KE was still rising at
15,000 days. At real Jupiter g (22.9 vs 7.8 m s⁻²) the column mass is ~3×
smaller, so radiative adjustment should be ~3× faster. Eddy
equilibration has no such shortcut.

Plan per heat-flux profile:
1. Column RCE for that profile (cheap, minutes).
2. T85 (or T170) 3D run from that state until KE and jets are statistically steady (Stage 2 low-res sweep; this also gives the large-scale answers).
3. Spectral interpolation to the target resolution; run only the adjustment (fast eddy scales) plus a statistically steady averaging window there.

## 4. Cost on one A40 (measured 2026-11-06)

Benchmark: `benchmark_real_jupiter_resolution.py`, the paper configuration
(grey radiation + dry convection + drag, 40 levels on Isca's grid, 3 bar,
per-field diffusion) at real Jupiter radius/rotation/gravity. ms/step is
independent of dt. At T85 the benchmark gives 10.2 ms/step, matching the
production runs (74 s per 50 days at dt = 10 min).

| T | ms/step | peak GPU memory | dt (estimate*) | GPU-h per 1,000 d |
|---|---|---|---|---|
| 85 | 10.2 | 0.3 GB | 20 min | 0.20 |
| 170 | 37.2 | 0.6 GB | 10 min | 1.5 |
| 213 | 65.7 | 1.0 GB | 8 min | 3.3 |
| 340 | 232 | 2.2 GB | 5 min | 18.6 |
| 426 | 397 | 3.4 GB | 4 min | 39.7 |

\* dt from a Courant number ~0.1 at 150 m/s winds, consistent with the small-Jupiter T85 runs (dt = 10 min at 627 km
spacing). **Partly verified (2026-11-06):** real-Jupiter T85 at dt = 20 min
ran stably for 1,500 days (`run_real_jupiter_t85_dt_check.py`) at 0.22
GPU-h per 1,000 days, matching the table. Winds were still spinning up
(max 82 m/s at day 1,500 vs ~150 m/s on Jupiter), so stability with
fully developed jets is not yet shown; re-check during the T85 sweep. Halving dt doubles every
cost below. Vertical diffusion, if adopted, adds ~30 % (0.47 → 0.62 GPU-h
per 1000 d at small-Jupiter T85).

**Memory is not the limit**: T426 needs only 3.4 GB of the A40's 46 GB.
(The pilot's "29 GB of captured constants" warning at T340 was a 60-level,
25-bar setup; it did not stop this configuration.) **Time is the limit.**
Cost per doubling of resolution is ~×4-8 per 1000 days (×3 per step,
×2 from dt).

### Experiment cost

Assumptions: 6 heat-flux profiles (e.g. del_flux ∈ {-8,-4,0,+4,+8} plus one
alternative shape) + 1 resolution-convergence repeat = 7 high-resolution
runs; each runs ~3,500 days at high resolution (~1,000 d adjustment after
interpolation from a spun-up low-resolution state + ~2,500 d averaging).

| resolution | GPU-h per experiment | 7 experiments | wall time on 1 A40 (24/7) | A40-class GPUs for ~2-week turnaround |
|---|---|---|---|---|
| T170 | 5 | 36 | 1.5 days | 1 |
| T213 | 12 | 81 | 3.4 days | 1 |
| **T340** | **65** | **455** | **19 days** | **~2** |
| T426 | 139 | 970 | 41 days | ~3 |

Plus the low-resolution spin-up sweep, which also gives the large-scale
answers: per profile ~30,000 days (the small-Jupiter circulation took
~30,000 days to saturate). T85: ~6 GPU-h per profile, ~36 GPU-h for 6.
T170: ~45 GPU-h per profile, ~270 GPU-h (11 days). T85 spin-up then
interpolation is the cheap route.

**Reading:** the paper's minimum (T340 for polar turbulence and cap size)
is feasible on the one A40 in ~3 weeks of exclusive use, or ~2 weeks on
two GPUs. T426 needs ~3 GPUs for a 2-week turnaround. A T682 polar-cyclone
study (est. ~300 GPU-h per 1,000 days) is out of reach on one GPU.

### Multi-GPU

dinosaur has built-in SPMD support (`CoordinateSystem(spmd_mesh=...)`, a
JAX mesh with axes x, y, z used by the spectral transforms). The Jupiter
physics modules (radiation, convection, drag, sponge, vertical diffusion)
are column-local, so they should shard without communication, but they
have never been run sharded; the spectral transforms need cross-device
communication, so scaling efficiency is unknown. This machine has one
GPU, so sharding cannot be tested here: it needs a multi-GPU node (4-8
GPUs, ideally NVLink). For several independent experiments, the simpler
route is *ensemble parallelism*: one experiment per GPU, no sharding
needed. 7 experiments on 4 GPUs ≈ 2 rounds.
