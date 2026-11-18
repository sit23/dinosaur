> **2026-11-18 corrections (polerow_diagnosis.md):** saved u, v are clip=True artefacts near the poles, so recompute EKE from ζ, δ with clip=False (true polar-cap EKE: −8 0.37 … +8 5.34, ×14.5). The −8 cyclone preference is RETRACTED (grid-scale ζ noise at −8, at T85 and T170). Vortex size grows only ~25 % with del_flux at a fixed spectral cutoff.

# del_flux sweep: first results (2026-11-16)

Five 10,000-d runs of small-Jupiter T85 in the validated configuration (drag everywhere + Isca sponge + Isca κ, no vertical diffusion). Each branches from day 27,000 of the validation run. The internal flux uses Isca's Legendre-P2 profile with global mean 5.7 W/m²; positive del_flux is equator-enhanced. Statistics come from the last 3,000 d (every second 50-d chunk, `sweep_analysis.py`).

**Drift** (`sweep_drift.py`): KE changes by −5 % to +2.4 % over the last 2,000 d, and deep T by at most −0.10 K (del_flux = +8). No run was extended.

| del_flux | F_int eq / pole (W/m²) | KE (J/kg) | u_eq 1 bar | NH 1-bar jets (> 3 m/s) | EKE 1 bar at 88.9° | AHT peak, direct / implied (PW) | TE peak | MMC max |
|---|---|---|---|---|---|---|---|---|
| −8 | 3.0 / 11.0 | 7.5 | −16.3 | none | **37** | 0.77 / 0.68 | 0.50 | 0.70 |
| −4 | 4.4 / 8.4 | 4.2 | −6.1 | none | **38** | 2.22 / 1.89 | 1.48 | 0.80 |
| 0 | 5.7 / 5.7 | 9.8 | −5.4 | 17.5°, 37°, 58° | 12 | 4.04 / 3.93 | 3.07 | 1.27 |
| +4 | 7.0 / 3.0 | 31.6 | −7.4 | 19°, 41°, 64° | 4 | 6.21 / 6.17 | 5.25 | 1.53 |
| +8 | 8.4 / 0.4 | 59.0 | −8.8 | 20°, 47°, **71°** | 3 | 8.42 / 8.38 | 7.87 | 1.53 |

Headlines:
1. **The atmosphere compensates the internal-flux pattern.** TOA net flux at the equator and the pole barely changes across the sweep (equator −3.0 to −3.5, pole −13.4 to −13.9 W/m²). Instead the atmospheric heat transport changes by a factor of ~11 (0.8 → 8.4 PW), almost all of it in transient eddies. Pole-enhanced flux opposes the solar gradient, so the equator–pole contrast and the transport collapse. Equator-enhanced flux adds to it.
2. ~~Polar turbulence rises for pole-enhanced flux.~~ **RETRACTED (check 1 below):** the 37–38 J/kg is on the pole-most Gaussian row only. Area-weighted over the polar cap, EKE *falls* for pole-enhanced flux.
3. **The last jet moves poleward with equator-enhanced flux** (58° → 64° → 71°), and jet speed and KE grow (KE ×6 from 0 to +8). For del_flux ≤ −4 there are no 1-bar jets above 3 m/s.
4. The equatorial flow stays retrograde in every run, which is the known validation difference.

Caveats:
- Small-Jupiter, T85, drag everywhere: the strong drag damps the jets, so jet speeds are not Jupiter-like.
- The EKE "polar turbulence" metric is a first look; vortex/cyclone diagnostics are still to do.
- The AHT closure is poorer for del_flux = −8 (RMS 0.61 PW against a 0.77 PW peak), probably the T-filter transport (aht_closure.md), which matters relatively more when the transport is small.

## Checks requested by the director (2026-11-16)

**(1) Sign convention and per-run summary.** del_flux is Isca's Legendre-P2 contrast: F_int(lat) = 5.7 + (del_flux/3)(1 − 3 sin²lat). F_int(equator) − F_int(pole) = del_flux, so **negative = pole-enhanced, positive = equator-enhanced**. EKE is at 1 bar and area-weighted.

| del_flux | pattern | F_int eq / pole | AHT peak (direct) | TE peak | MMC max | KE | EKE 70–90°N | EKE 30–60°N | last 1-bar jet (> 3 m/s) |
|---|---|---|---|---|---|---|---|---|---|
| −8 | pole-enhanced | 3.0 / 11.0 | **0.77 PW** | 0.50 | 0.70 | 7.5 | 1.25 | 0.45 | none |
| −4 | pole-enhanced | 4.4 / 8.4 | 2.22 | 1.48 | 0.80 | 4.2 | 1.38 | 0.70 | none |
| 0 | uniform | 5.7 / 5.7 | 4.04 | 3.07 | 1.27 | 9.8 | 1.63 | 3.07 | 58° |
| +4 | equator-enhanced | 7.0 / 3.0 | 6.21 | 5.25 | 1.53 | 31.6 | 1.79 | 6.66 | 64° |
| +8 | equator-enhanced | 8.4 / 0.4 | **8.42 PW** | 7.87 | 1.53 | 59.0 | 4.18 | 11.45 | 71° |

- Pole-enhanced flux opposes the solar equator–pole heating contrast, so the transport and the eddies collapse. Equator-enhanced flux adds to it.
- **Polar-cap EKE rises monotonically with del_flux** (1.25 → 4.18). It does NOT rise for pole-enhanced flux.
- The −4/−8 1-bar EKE spike (37–38 J/kg) sits on the pole-most row only (88.9°). It drops to 7 at 87.5° and below 1 by 80°. This is a single-row cross-polar flow (wavenumber 1 at the pole). Given the earlier pole-row numerical failures, treat it as suspect until checked at T170.

**(2) The −8 direct-vs-implied mismatch** (`aht_budget.py`, days 7,000–10,000):
- Radiation-implied AHT is *equatorward* (−0.5 to −0.66 PW at 15–36°): the pole is heated by F_int = 11 W/m². Direct AHT is poleward (+0.25 to +0.77 PW). RMS 0.61 PW, max 1.0 PW.
- **It is not the T filter** (≤ 0.1 PW).
- It is the kinetic-energy sink: the vorticity/divergence filters remove 1.53 W/m² of KE globally without returning it as heat (uniform case: 1.10 W/m²). In −8 this sink sits where the residual KE is (the pole region), so it implies ~1–2 PW of poleward supply that radiation cannot see.
- The model's global budget does not close by about this amount (next check). The term has the right sign and the right order of magnitude, but adding it does not close the latitudinal residual exactly, because the matching source is unidentified.
- **Consequence:** the energy-conserving KE filter (return the filter's KE loss as heat), deferred on 2026-11-10, matters for the pole-enhanced runs and should be done before the paper's AHT figures.

**(3) Global energy closure**, by 1,000-d window (days 7–8k / 8–9k / 9–10k). Column heating = TOA net down (ASR − OLR) + 5.7. Storage is the tendency of column energy.

| del_flux | TOA net (W/m²) | column heating | storage |
|---|---|---|---|
| −8 | −5.499 / −5.499 / −5.499 | +0.201 | −0.01 / 0.00 / 0.00 |
| −4 | −5.503 / −5.502 / −5.502 | +0.198 | 0.00 |
| 0 | −5.523 / −5.522 / −5.522 | +0.178 | 0.00 |
| +4 | −5.528 / −5.528 / −5.526 | +0.173 | −0.22 / −0.06 / −0.15 |
| +8 | −5.547 / −5.545 / −5.542 | +0.155 | −0.32 / −0.32 / −0.23 |

- Every run takes up a steady +0.15–0.20 W/m² (3 % of F_int) that is not stored, with no trend.
- This is a constant numerical energy sink, the same in all runs (the validated run had +0.18). It is not a drifting imbalance, so "TOA barely changes" does not hide a trend.
- The +4/+8 runs are still losing a little column energy (−0.2 to −0.3 W/m²); see (4).
- The open item: the column heating plus the filter KE sink (−1.1 to −1.5 W/m²) does not sum to the storage. The missing source is presumably the dycore's own energy non-conservation (aht_closure.md).

**(4) Deep-level equilibration.**
- Radiative timescale of the whole column: C/(4σT_e³), with C = c_p p_s/g = 4.8×10⁸ J m⁻² K⁻¹ and T_e = 134 K (OLR 18.4 W/m²). That gives **τ_rad ≈ 10,000 d**.
- Mass-weighted deep T (bottom 12 levels), sampled every 500 d:
  - del_flux 0, −4, −8: flat at 204.27 → 204.26 K (no adjustment needed; the global mean F_int is unchanged).
  - +4: 204.27 → 203.87 K. Exponential fit τ ≈ 10,000 d, 0.26 K still to go.
  - +8: 204.27 → 203.43 K. Fit τ ≈ 7,800 d, 0.33 K still to go.
- So 10,000 d is ~1 τ_rad. That is enough for the negative and uniform runs. The +4/+8 deep layers are still cooling slowly (≤ 0.33 K remaining, ~0.04 K per 1,000 d now).
- The adjustment is small next to the 4.5 K equator–pole contrast, and KE shows no trend. It should be stated in the paper, or the +4/+8 runs extended by ~10,000 d (~9 GPU-h) if Stephen wants them fully equilibrated.

**(5) Summary figure:** `fig_sweep_summary.png` shows 1-bar zonal-mean u, 1-bar EKE and total northward AHT vs latitude for all five runs. It uses a diverging blue–grey–red scale for del_flux, and the pole-row EKE spike is annotated at both poles. Input: /disca/share/sit204/dinosaur_runs/sweep_summary_T85.npz (from sweep_analysis.py). The palette was not run through the colourblind validator (no Node on this machine); it uses the reference diverging pair.

## Snapshot vortex census (T85, no tracking; `vortex_census.py`, 2026-11-16)

Method:
- Connected regions poleward of 50° at ~1 bar where ζ′ = ζ − [ζ] exceeds 2× that snapshot's std of ζ′ (50–87.5°), with ≥ 4 grid points; periodic in longitude.
- Cyclonic = ζ′ has the sign of f.
- The pole-most 2 rows are excluded.
- 40 snapshots, one per 50 d, from the last 2,000 d.

| del_flux | cyclones / hemisphere | anticyclones / hemisphere | median radius (km) | median peak \|ζ′\| (s⁻¹) | mean \|lat\| | pole-row \|ζ′\| / band std |
|---|---|---|---|---|---|---|
| −8 | **9.6** | **4.1** | 375 / 343 | 6.3e-6 | **75°** | 0.70 |
| −4 | 13.7 | 11.5 | 512 / 521 | 6.6e-6 | 66° | 0.56 |
| 0 | 18.8 | 18.4 | 579 / 581 | 9.8e-6 | 60° | 0.41 |
| +4 | 17.3 | 16.7 | 656 / 669 | 1.1e-5 | 61° | 0.35 |
| +8 | 15.2 | 13.7 | 697 / 705 | 1.1e-5 | 61° | 0.18 |

- Vortex size grows with del_flux (375 → 700 km), and so does peak |ζ′|.
- **Hint of a cyclone preference at high latitude for pole-enhanced flux** (−8: 2.3 : 1 cyclones to anticyclones, centred at 75°). The other runs are symmetric.
- Caveats: the −8 vortices are near grid scale at T85 (grid ~630 km). The threshold is relative to each run's own variability. The pole-row signal relative to the band grows for pole-enhanced flux (0.70 vs 0.18). All of this is to be re-checked at T170, with the pole rows reported separately.
