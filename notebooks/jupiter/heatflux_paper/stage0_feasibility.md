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

## 4. Cost (to be filled from the A40 benchmarks)

PENDING: benchmark_real_jupiter_resolution.py (ms/step and peak memory
at T85/T170/T213/T340/T426 for the paper configuration), plus the stable
time step at each resolution.
