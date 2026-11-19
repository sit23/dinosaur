# keheat and the model size, in plain terms (worker-greyrad, 2026-11-19)

**1. What keheat is.** dinosaur needs a small-scale filter to stay stable. It damps vorticity and divergence near the grid scale, and that removes kinetic energy (KE). Without keheat, that KE just disappears, a small energy leak (~0.2 W/m² against ~5.5 W/m² of emitted flux). keheat puts it back as heat at the same grid point and level where it was removed, like friction heating.
**How it differs from Isca.** Isca also puts the lost energy back, but it spreads it as one uniform temperature increase over the whole atmosphere. So the total returned is the same and only the location differs: dinosaur puts the heat where the eddies and jets are being damped; Isca puts it everywhere evenly.
**Why it adds ~2–3 J/kg of KE (measured; the mechanism is not proven).**
- Measured, as KE of the time-mean flow: sigma core 6.5 with no return → 9.3 with keheat; hybrid core 10.5 → 12.3. Isca (uniform return) is 8.1.
- The extra KE is almost all in the zonal-mean jets at mid-levels (0.5–2 bar), not in the eddies.
- Leading explanation: the filter removes most KE where the eddies are strongest, in the mid-latitude storm tracks at the jet levels. Putting the heat back there warms those latitudes and levels a little. That changes the north–south temperature gradient that powers the eddies, which in turn drive the jets. A uniform return can't do this, because it changes no gradients.
- Not yet tested. The direct test is a uniform-return run (Isca-style). If its KE is lower than keheat's, the location of the heat is the cause. This needs a small code change plus about 3 GPU-h.

**2. Model size (for STFC).** All production runs are "small Jupiter": radius 25,559 km (37 % of Jupiter's 69,911 km) and rotation 1.01e-4 s⁻¹ (58 % of Jupiter's 1.76e-4). That is the same planet as Isca's small_giant_planet reference, so the dinosaur–Isca comparison is like for like. Resolution: T85 (128 × 256 grid, 40 levels to 3 bar), grid spacing ≈ 630 km. The T170 small-Jupiter run (−8 only, 5,000 d) has ≈ 310 km spacing.
- **Full-size Jupiter needs higher resolution for the same eddy resolution.** At T85 a full-size Jupiter has ≈ 1,700 km spacing, too coarse for the ~1,000–2,000 km deformation radius. T170 gives ≈ 860 km; T341 gives ≈ 430 km.
- **Cost on one A40** (from dinosaur_cost_per_jovian_year.md; real-Jupiter timesteps are Courant estimates, and only T85 has been tested at full size):
  - T170: ~4–6 GPU-h per Jovian year, so ~45–65 GPU-h per run of ~10 Jovian years.
  - T341: ~40–80 GPU-h per Jovian year, so ~400–800 GPU-h per run.
  - A 5-case heat-flux sweep is therefore ~250–330 GPU-h at T170, or ~2,000–4,000 GPU-h at T341. Equilibration length at full size is untested and could be longer.
