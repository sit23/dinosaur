# Filter sensitivity of the T85 metrics (methods/uncertainty result, 2026-11-18)
Setup: fix+keheat, 300-d branches from the 2,000-d branch end states, del_flux −8 and 0. Run dirs: /disca/share/sit204/dinosaur_runs/edgetest.
Three horizontal-filter choices for vorticity (divergence del² 2 h and T del⁴ 24 h unchanged):
- **ctl:** del⁴, τ = 12 h at the truncation (the validated config).
- **vf:** del⁸, τ = 3 h.
- **ec:** ctl plus an edge cutoff on ζ and δ for n > 75, exp(−dt/1 h·((n−75)/10)²), with the KE returned as heat.

Metrics are given as h1/h2 = days 0–150/150–300; the ctl h1 vs h2 spread is the variability. Census: ζ at n ≤ 60, last 300 d. Edge = ζ variance fraction in n = 81–85 at ~1 bar.

| del_flux | filter | KE | polar cap EKE 70–85N | AHT direct (PW) | AHT implied (PW) | NH jets (°) | census cyc/anti, radius (km) | edge frac | ζ parity spike |
|---|---|---|---|---|---|---|---|---|---|
| −8 | ctl | 8.53/8.57 | 0.38/0.40 | 0.66/0.77 | 0.67/0.67 | none | 12.1/10.9, 628/598 | 0.61 | yes (140×) |
| −8 | vf | 8.57/8.10 | 0.43/0.44 | 0.47/0.52 | 0.65/0.65 | none | 10.1/8.8, 647/654 | 0.14 | yes (25×) |
| −8 | ec | 8.08/7.68 | 0.20/0.16 | 0.44/0.55 | 0.65/0.65 | none | 11.9/11.9, 622/637 | 0.04 | no |
| 0 | ctl | 10.95/11.04 | 1.45/2.17 | 4.48/4.35 | 3.95/3.95 | 18.9/37.1/58.1 | 16.5/17.6, 712/693 | 0.085 | weak (4.4×) |
| 0 | vf | 12.83/13.65 | 3.38/2.34 | 3.80/3.65 | 3.96/3.95 | 18.9/37.1/58.1 | 12.8/13.3, 771/786 | 0.027 | weak (2.5×) |
| 0 | ec | 9.36/9.20 | 0.58/0.97 | 3.47/3.61 | 3.95/3.93 | 18.9/37.1/58.1 | 16.9/18.2, 699/694 | 0.009 | no |

## Robust vs filter-sensitive
- **Robust to the filter (use these as headline metrics):**
  - Jet latitudes: identical in all runs.
  - Implied AHT: 0.65–0.67 and 3.93–3.96 PW, a spread under 3 %.
  - Census counts and radii at n ≤ 60 at del_flux 0 (ec vs ctl within ±3 %; vf −22 % in count).
  - At −8, census counts become symmetric once the edge mode is removed (11.9/11.9), which confirms the retraction of the cyclone preference.
- **Filter-sensitive (report with uncertainty):**
  - KE: −15 % to +24 % at 0, ±10 % at −8.
  - Polar-cap EKE: about ×0.4 to ×1.6 at 0, ×0.4 to ×1.1 at −8.
  - Direct AHT: 3.5–4.5 PW at 0 (bracketing the implied 3.95), 0.44–0.77 at −8.
  - So the direct-vs-implied AHT "gap" is a filter artefact. Use the implied AHT.
- **Polar EKE at 1 bar sits largely at the filter scales** (halved by a cutoff that only touches n > 75). At T85 the polar turbulence isn't resolved, so polar-EKE results need T170+ and a resolution-convergence check.

## Decision (director, 2026-11-18): option (2)
- Neither filter passes the "large scale at 0 changes less than its variability" criterion.
- Keep the validated filter (ctl). Report this table as the filter uncertainty.
- Use the n ≤ 60 census and the implied AHT.
- The edge cutoff code stays in (--edge_n0, off by default) for future tests.
