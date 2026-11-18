# (C) item 4: pole-row spike diagnosis (2026-11-18, CPU only, no GPU used)

## Result: the pole-row spike is an OUTPUT artefact, not dynamics
- Saved u, v come from `vor_div_to_uv_nodal(..., clip=True)` (default) in `jupiter_gcm_utils.trajectory_to_xarray` (line 101). That zeroes the top total wavenumber of u cos φ, which an exact inversion needs. Dividing by cos φ then amplifies the error at the last Gaussian rows.
- The dynamics never see this. `primitive_equations.py:186` (aux state `cos_lat_u`, used for advection, KE, the Rayleigh drag and the sponge) and the keheat filter (`jupiter_gcm_utils.py:570`) both use clip=False.
- Test (polerow_clip_test.py): rebuild u, v from the saved ζ, δ both ways (clip=True reproduces the saved u to 4e-4 m/s). EKE at ~1 bar:

| run | pole row clip=True / clip=False (J/kg) | 70–85N cap clip=True / clip=False | rows affected > 10 % |
|---|---|---|---|
| T85 −8 sweep | 34.6 / 0.22 (×156) | 0.77 / 0.38 (×2.0) | poleward of ~67° (×1.2 at 67°, ×3.4 at 82°) |
| T85 0 fix+keheat | 12.1 / 2.1 | 1.63 / 1.53 (+6 %) | poleward of ~80° |
| T85 +8 sweep | 3.7 / 2.2 | 4.24 / 4.21 (+1 %) | last 2 rows |
| T170 −8 | 39.1 / 23.1 | 0.93 / 0.89 (+5 %) | poleward of ~81° |

- Zonal-mean u is unaffected except at the last 1–2 rows, so the jet latitudes stand. ζ is exact, so the census is unaffected by THIS artefact (but see below).
- Corrected polar-cap EKE (pre-fix sweep; the cap result in sweep_results.md needs updating): −8 0.38, 0 ~1.5, +8 4.2. The increase with del_flux is STRONGER (×11 from −8 to +8, not ×5.5).
- With clip=False, T170 −8 EKE still rises towards the pole (2 J/kg at 84.6° → 23 at 89.5°). A flow across the pole has finite u, v at the pole, so this can be physical; T85 −8 is flat (0.2–0.4). Minor; not pursued.

## Proposed fixes (none applied to production yet)
1. Output: `clip=False` in `trajectory_to_xarray` (one line, output only). Existing data: recompute u, v and every EKE diagnostic from the saved ζ, δ (exact, no rerun needed). For the paper, add clip=False recomputation in branch_compare.py / sweep_analysis.py.
2. `vertical_diffusion.py:424` also uses clip=True. That puts the spurious pole-row shear into the Richardson number, which is a plausible cause of (C) item 3 (vertical heat diffusion unstable at the pole row). Change to clip=False and retest item 3 with it. Vertical diffusion is off in the validated config.
3. No dynamical fix needed. Scope tests 2 and 3 (tendency spike, 500-d GPU branch) are unnecessary.

## NEW finding: grid-scale vorticity noise at del_flux −8 (affects the census)
- Fraction of ζ enstrophy at n = 81–85 (top 5 of 85; near_truncation_enstrophy.py, last 10 snapshots) by level 0/10/20/30/35/39:
  - −8 sweep: 0.30/0.00/0.67/0.59/0.11/0.63
  - −8 keheat: 0.32/0.00/0.69/0.59/0.09/0.65
  - 0 keheat: 0.11/0.00/0.02/0.08/0.02/0.14
  - +8: 0.011 at level 30
  - The noise spans all m, so it isn't polar.
- T170 −8: 35 % at level 30 in n = 162–170. It does NOT go away with resolution, so it has a grid-scale SOURCE at −8, not an under-resolved cascade. Suspect: dry convective adjustment (−8 heats the polar interior from below) acting column by column; or the filter is too weak for that forcing. Not yet diagnosed.
- KE is unaffected (KE at n = 81–85 is 1.6 % of total at −8), so KE, AHT and jets stand.
- **Census with ζ low-passed (CENSUS_NMAX env var in vortex_census.py), −8 keheat, last 1,000 d:**
  - Full: cyclones 9.3, anticyclones 5.1, radius 376/343 km.
  - n ≤ 60: 12.2 / 11.7, radius 612/616 km. n ≤ 42: 8.4 / 8.6, radius 718/744 km.
  - 0 keheat: full 17.1/18.1 (610/599 km); n ≤ 60 16.2/15.6 (689/710 km).
  - **The −8 cyclone preference is RETRACTED: it was grid-scale noise.** The vortex size growth with del_flux mostly disappears too (n ≤ 60: −8 ~614 km vs 0 ~700 km).
- Next (proposal): diagnose the −8 noise source on CPU (~0.5 d). Look at the T noise and convection-mask structure and which tendency term (tendency_by_term.py) injects energy at n > 80. Then fix (smooth the convective adjustment, or use a stronger/scale-aware filter) before the −8 reruns and the census/tracking work.
