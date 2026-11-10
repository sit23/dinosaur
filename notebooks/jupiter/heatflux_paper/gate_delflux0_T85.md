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

**Gate INCONCLUSIVE: not spun up, and probably under-resolved.** No superrotation and no Jupiter-like jets
in either run. With the S&L mask the equatorial jet is retrograde and still strengthening. KE is tiny (7–11 J/kg)
and still rising, and the column is still taking up +0.31 W/m². No NaNs.

Three checks (CPU, 2026-11-10):
1. **The sponge is not the block.** The earlier real-Jupiter T85 run with no sponge (rc = 0.84) is just as weak at
   days 1,000–1,500: KE 7.7 vs 5.2, u_eq −2.3 vs −3.5 m/s at 1 bar, max zonal-mean |u| 14 m/s.
2. **Measured deformation radius** (40°, 0.1–1 bar, N from zonal-mean θ, L_D = NH/f):

   | config | N (s⁻¹) | H (km) | L_D (km) | T85 grid (km) | grid / L_D |
   |---|---|---|---|---|---|
   | real Jupiter, T85 | 0.011 | 21 | ~1,050 | 1,755 | **1.7** (unresolved) |
   | small Jupiter, T85 (validation) | 0.0036 | 63 | ~1,720 | 627 | **0.36** |

   The same grid/L_D for real Jupiter needs T340 (439 km → 0.42). T213 gives 0.67 and T170 0.84.
3. **S&L 2009 spin-up** (paper text): "All simulations were first spun-up at T85 horizontal resolution for 10000
   simulated (Earth) days", then T213 "for at least 18000 additional days". No sponge (stress-free top). Exponential-cutoff
   hyperdiffusion, 2 h at the smallest scale. Drag ramps from σ = 1 to zero at σ_b = 0.8 (ours: 0.85). Starts from rest
   in radiative-convective equilibrium.

So a 4,000-d T85 run from rest is far short of S&L's ~28,000-d T85→T213 spin-up. It cannot be a gate for superrotation.

Real-Jupiter AHT: not interpretable until the column is equilibrated (it is still taking up 0.3 W/m²; large mass correction).
