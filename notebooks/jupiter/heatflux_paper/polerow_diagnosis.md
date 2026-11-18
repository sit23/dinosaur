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
- Corrected polar-cap EKE, like for like (fix+keheat branches, last 1,000 d, clip=False): −8 0.37, 0 1.53, +4 2.12, +8 5.34 (clip=True: 0.75/1.63/2.16/5.37). The increase with del_flux is STRONGER: ×14.5 from −8 to +8 (×7.2 with clip=True).
- **The spike and the −8 grid noise (below) are one mechanism.** The clipped term is u cos φ's n = L+1 component, which is fed by ψ, χ at n ≈ L. At −8, 59 % of the 1-bar enstrophy is at n = 81–85, so the clip error is largest there.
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
- **Same-cutoff census, all T85 runs** (keheat branches; −4 = pre-fix sweep), cyclones/anticyclones per hemisphere, median radius (km):

| del_flux | full | n ≤ 60 | n ≤ 42 |
|---|---|---|---|
| −8 | 9.3/5.1, 376/343 | 12.2/11.7, 612/616 | 8.4/8.6, 718/744 |
| −4 | 13.9/11.9, 506/514 | 14.9/15.4, 722/726 | 10.2/11.2, 804/785 |
| 0 | 17.1/18.1, 610/599 | 16.2/15.6, 689/710 | 11.2/10.7, 827/828 |
| +4 | 17.1/16.3, 629/679 | 14.3/14.2, 740/777 | 10.0/9.8, 923/957 |
| +8 | 15.4/13.6, 713/730 | 14.3/13.0, 766/773 | 11.0/9.7, 888/911 |

- **T170 −8 census** (ζ resolved to n = 170):
  - full: 26.4/26.9, radius 201/199 km. The radius halves with the grid, so these are grid-scale features.
  - n ≤ 120: 10.6/9.3, 313/321 km.
  - n ≤ 85: 5.5/5.5, 454/462 km.
  - No cyclone preference at any cutoff, and nothing at ~400 km survives at T170. So it is not an under-resolved real feature either.
- **Verdict: the −8 cyclone preference is RETRACTED** (grid-scale noise at both resolutions).
- **The size trend survives only weakly.** At the same cutoff, radius grows ~25 % from −8 to +4/+8 (n ≤ 60: 614 → 722 → 700 → 758 → 770; n ≤ 42: 731 → 795 → 828 → 940 → 900). The full-resolution ×2 was mostly the noise in −8 and −4.
- −8 has the fewest vortices at n ≤ 60. The census needs a fixed physical cutoff (or a tracker on smoothed ζ) for the paper.
- Level 0 carries noise (30 % at −8, 10 % at 0) while level 10 is ~0 in every run. That suggests a separate source at the top, which fits (C) item 1 (thick top layer), so item 1 may not be safely deferrable.
- Direct AHT: aht_dinosaur.py reads the saved (clipped) v, and aht_budget.py uses the default clip. A random v error mostly cancels in v'T', but the unexplained −8 regional AHT gap sits where the clip error and the noise are largest. Recompute it with clip=False as part of the noise diagnosis.
- Next (proposal): diagnose the −8 noise source on CPU (~0.5 d). Look at the T noise and convection-mask structure and which tendency term (tendency_by_term.py) injects energy at n > 80. Then fix (smooth the convective adjustment, or use a stronger/scale-aware filter) before the −8 reruns and the census/tracking work.
