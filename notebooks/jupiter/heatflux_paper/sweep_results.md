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
2. **Polar turbulence rises for pole-enhanced flux.** Polar EKE at 1 bar is 37–38 for del_flux −4 and −8 vs 12 (uniform) and 3–4 (equator-enhanced), while the mid-latitude eddies and jets vanish. This is the paper's target observable.
3. **The last jet moves poleward with equator-enhanced flux** (58° → 64° → 71°), and jet speed and KE grow (KE ×6 from 0 to +8). For del_flux ≤ −4 there are no 1-bar jets above 3 m/s.
4. The equatorial flow stays retrograde in every run, which is the known validation difference.

Caveats:
- Small-Jupiter, T85, drag everywhere: the strong drag damps the jets, so jet speeds are not Jupiter-like.
- The EKE "polar turbulence" metric is a first look; vortex/cyclone diagnostics are still to do.
- The AHT closure is poorer for del_flux = −8 (RMS 0.61 PW against a 0.77 PW peak), probably the T-filter transport (aht_closure.md), which matters relatively more when the transport is small.
