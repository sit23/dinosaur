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

## Option A: small Jupiter T85, S&L drag mask + sponge (2,000 d from the 40k state)
rc = 0.96 (drag only poleward of 16.3°), kf = 0.05/day, Isca sponge, otherwise the 40k configuration.

| window | KE | u_eq 1 bar | u_eq 0.3 bar | ±25° jet, 1 bar |
|---|---|---|---|---|
| 40k (rc 0.84, no sponge) | 494 | −50 | −48 | 59 |
| d 0–500 | 170 | −50 | −47 | 36 |
| d 500–1,000 | 122 | −49 | −49 | 23 |
| d 1,000–1,500 | 128 | −51 | −53 | 19 |
| d 1,500–2,000 | 143 | −55 | −55 | 16 |

**With resolved eddies, the S&L mask does NOT move the flow towards
superrotation.** The equatorial jet stays retrograde and slowly strengthens
(−50 → −55 m/s), and nothing in ±5° goes above +0.2 m/s at any level. The
off-equatorial jets weaken (59 → 16 m/s). No NaNs.

Caveats:
- This branch starts from a strongly retrograde state. If the flow has
  multiple equilibria (hysteresis), a spin-up from rest could differ.
  S&L started from rest.
- 2,000 d is short compared with the ~30,000 d the original jets took to form.
- Small Jupiter is not S&L's parameter regime (reduced radius and Ω).

Remaining differences from S&L's set-up:
- Convection: S&L use a quasi-equilibrium relaxation scheme. In their
  account, superrotation needs convection reaching the upper troposphere at
  low latitudes to generate equatorial Rossby waves.
- Exponential-cutoff hyperdiffusion (2 h) vs our per-field filter.
- σ_b = 0.8 vs 0.85.
- No sponge.

## Option B (T85 stage): real-Jupiter S&L mask + sponge extended to 10,000 d (S&L's T85 spin-up length)

| window | KE | u_eq 1 bar | u_eq 0.3 bar | off-equatorial 1-bar winds |
|---|---|---|---|---|
| d 3,500–4,000 | 10.7 | −12.5 | −18.4 | ≤ ±15 m/s |
| d 5,000–5,500 | 14.9 | −15.1 | −21.6 | |
| d 6,500–7,000 | 18.3 | −16.9 | −23.6 | |
| d 8,000–8,500 | 22.2 | −19.2 | −25.5 | |
| d 9,500–10,000 | 24.3 | −17.7 | −27.4 | ≤ ±22 m/s, no jet structure |

- KE is still rising, about 2 J/kg per 1,000 d.
- The equatorial flow stays retrograde at every level within ±5°.
- No NaNs.
- S&L do not report their T85-stage state; they took T85 to T213 and spun up ≥ 18,000 d more.
- With real-Jupiter grid/L_D = 1.7, this T85 state is a starting point for a higher-resolution spin-up, not a test of superrotation.
- Checkpoint: runs/real_jupiter_t85_sponge_dragsl_del_flux_0 (resumable; could be interpolated to T170/T213).

## Hysteresis test: small Jupiter T85, S&L mask + sponge, spun up FROM REST (10,000 d)
The same configuration as option A, but started from rest: horizontally uniform global-mean T(p), no winds.

| window | KE | u_eq 1 bar | u_eq 0.3 bar | max u in ±5° (any level) | NH 1-bar max |
|---|---|---|---|---|---|
| d 500–1,000 | 3 | −4.7 | −4.8 | +4.5 | 1 |
| d 1,500–2,000 | 5 | −8.4 | −7.8 | +1.0 | 2 |
| d 3,000–3,500 | 15 | −18.3 | −20.8 | 0.0 | 6 at 36° |
| d 5,000–5,500 | 37 | −30.1 | −31.1 | 0.0 | 9 at 34° |
| d 7,000–7,500 | 75 | −41.3 | −42.3 | 0.1 | 11 at 30° |
| d 9,500–10,000 | 134 | −54.8 | −50.9 | 0.1 | 12 at 29° |
| (option A, from 40k, d 1,500–2,000) | 143 | −54.7 | −55.2 | 0.2 | 16 at 26° |

**No hysteresis.** From rest, the equatorial jet becomes retrograde
monotonically and reaches the same state as the branch from the retrograde
40k run: u_eq −55 m/s, KE ~140. Only a brief +4.5 m/s appears early on.
The retrograde equatorial jet is therefore a robust property of this dinosaur
configuration (small Jupiter, T85, S&L drag mask, sponge, 5.7 W/m²), not a
memory of the initial state. KE is still rising at 10,000 d, but u_eq has
levelled at the option-A value. No NaNs.

So, at resolved eddy scales, neither drag mask (rc 0.84 or S&L's 0.96) nor
the initial state gives S&L-style superrotation. Remaining candidates:
- parameter regime (small vs real Jupiter);
- the convective relaxation time τ and the CIN veto;
- the hyperdiffusion (per-field del⁴ vs exponential cutoff);
- σ_b;
- the sponge (S&L have none).
Isca's small-Jupiter reference also has a retrograde jet (−68 m/s), so this
is shared with Isca's set-up, not a dinosaur defect.
