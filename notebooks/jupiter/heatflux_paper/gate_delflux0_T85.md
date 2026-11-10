# Stage-2 gate: real-Jupiter T85, del_flux = 0, with sponge (2026-11-10)

Script: `run_real_jupiter_t85_delflux_gate.py`. Two runs of 4,000 d each from rest,
dt = 20 min, ~0.9 GPU-h each. Real Jupiter radius/Ω/g, Isca κ/c_p, 5.7 W/m²
uniform internal flux, Isca sponge.
- **sl**: Schneider & Liu (2009) mask. S&L state drag "constant along the
  lower boundary poleward of 16.3° latitude", 0.05 day⁻¹, MHD drag confined
  within 0.96 R_J. Here: hard step at cos(lat) ≤ 0.96, kf = 0.05/day. Isca's
  zero_eq_drag (rc = 0.84, i.e. 32.9°) has the same idea with a wider
  drag-free band; Stephen's Isca S&L repro used it with kf = 1/20 d, sigma_b = 0.8.
- **full**: drag everywhere, 1/10 d, the T85 validation configuration.

| window (d) | sl: KE | sl: u_eq 1 bar / 0.3 bar | full: KE | full: u_eq 1 bar / 0.3 bar |
|---|---|---|---|---|
| 1000–1500 | 5 | −3.5 / −13.3 | 5 | −3.5 / −14.7 |
| 2000–2500 | 7 | −5.6 / −14.8 | 6 | −3.2 / −14.8 |
| 3000–3500 | 9 | −10.1 / −16.7 | 7 | −2.7 / −14.3 |
| 3500–4000 | 11 | −12.5 / −18.4 | 7 | −2.9 / −14.3 |

**Gate FAILED: no superrotation, and no Jupiter-like jets in either run.**
- With the S&L mask the equatorial jet is retrograde and still strengthening.
- The off-equatorial winds are ≤ 10 m/s apart from a polar 12 m/s feature, and KE is tiny (7–11 J/kg).
- The S&L run is still spinning up (KE doubled from 1,000 to 4,000 d).
- The column still takes up +0.31 W/m² (TOA net −5.39 vs F_int 5.7).
- No NaNs.

**Likely cause: resolution.** Real-Jupiter T85 has ~1,750 km grid spacing,
coarser than Jupiter's deformation radius (~500–1,000 km), so the baroclinic
eddies and convective Rossby waves that drive S&L's jets and superrotation
are not resolved. S&L used T213. The small-Jupiter validation config
(radius 25,559 km, Ω 1.01e-4 s⁻¹) at T85 has ~630 km grid spacing and a
larger deformation radius, which is why it develops vigorous eddies.
Caveat: even small Jupiter at T85 (dinosaur and Isca, zero_eq drag) has a
retrograde equatorial jet, so resolution may not be the only issue.

AHT on days 2,000–4,000 (radius 69,911 km used in the diagnostic, 2 % below dinosaur's
71,492 km; approximate): TE ~12–13 PW at 30–36°, MMC ~5 PW, SE ~2–3 PW.
Direct total ~17 PW vs radiation-implied ~25 PW, with a ±14 PW mass
correction. These are not meaningful while the column is still taking up
0.3 W/m²; AHT needs equilibrated runs.
