# L&S mode B T85 recheck: RESULT (2026-11-23; analyse_ls.py). Pre-registered in PREREG_LS.md; checklist LIKE_FOR_LIKE_LS.md
Window: last 500 d of 1,500-d runs from rest. KE in J/kg: "lvl" = unweighted level mean (GR-12 style) / "mass" = dσ-weighted; both cos-lat.

| run | total KE (time-mean of u²) | mean-flow KE | eddy KE | eddy / Isca (lvl, mass) | mean-flow / Isca (lvl, mass) |
|---|---|---|---|---|---|
| Isca (every-step ucomp_sq) | 180.62 / 75.24 | 178.73 / 74.49 | 1.89 / 0.75 | — | — |
| Isca (5-d snapshots, oracle) | 180.75 / 75.29 | 178.86 / 74.55 | — | — | — |
| D1 hybrid, paper high-wavenumber filter | 160.84 / 52.49 | 160.17 / 52.15 | 0.67 / 0.34 | **0.36 / 0.45** | 0.90 / **0.70** |
| D2 sigma, paper high-wavenumber filter | 156.15 / 51.10 | 155.42 / 50.74 | 0.73 / 0.36 | **0.39 / 0.48** | 0.87 / **0.68** |
| D3 hybrid, Isca-matched ∇⁸ high-wavenumber filter | 181.91 / 75.07 | 180.14 / 74.39 | 1.77 / 0.68 | **0.94 / 0.91** | 1.01 / 1.00 |

- **Method oracle PASSES:** Isca 5-d snapshots vs every-step u² total KE ratio = 1.001.
- **Gate PASSES:** Isca eddy fraction at days 300–400 = 3.0 % (≥ 1 %); in the window 1.05 %.
- **Pre-registered verdicts:**
  - D1: DEFICIT (eddy 0.36 < 0.6). Mean flow FAILS ±25 % on the mass-weighted metric (0.70; 0.90 unweighted): the paper high-wavenumber filter also weakens the deep, mass-weighted mean flow by ~30 %. (CORRECTED: the first version quoted only the unweighted 0.90.)
  - D2: DEFICIT (0.39); mean flow mass-weighted 0.68. The core does not matter.
  - D3: MATCH (eddy 0.94, mean flow 1.01, both within ±25 %).
- **Caveat, NOT EQUILIBRATED:** the snapshot-KE trend over the window is +14–15 %/500 d in ALL FOUR runs (pre-set flag 3 %/500 d). The deep 400-d relaxation is still spinning up. Every run drifts at the same rate and the comparison is at equal time, so the ratios are informative, but the result is PROVISIONAL. Single runs; the eddy fraction is small (~1 %); max |[ū]| ≈ 111 m/s in all.
- **Drift robustness (robust_ls.py, 5-d snapshots for all runs).** Eddy KE / Isca (lvl/mass) in two sub-windows and as zonal-deviation KE (immune to zonal-mean drift):
  - D1: 0.37/0.49 (days 1,000–1,250), 0.25/0.37 (1,250–1,500), zonal-dev 0.35/0.53;
  - D2: 0.38/0.48, 0.38/0.56, zonal-dev 0.38/0.55;
  - D3: 0.89/0.89, 0.94/0.94, zonal-dev 0.91/0.92.
  The deficit (D1/D2) and the match (D3) hold on every measure, so the drift does not drive the result.
- **Reading (no mechanism claimed; needs Stephen):** in L&S the eddy-KE deficit goes away when dinosaur's per-field high-wavenumber filter (div ∇² 2 h, vor ∇⁴ 12 h, T ∇⁴ 24 h) is replaced by Isca's ∇⁸ (2.19 h at dino's normalisation) on all fields. The core (hybrid vs sigma) has no effect. Note: in the grey-radiation setup, changing ONLY the divergence part to ∇⁸ (T2) did not help. D3 changes all three fields.
- **Suggested next (NOT launched, needs approval):**
  - (a) Extend the L&S runs (Isca ~7.5 h, dino ~3 h each) to check the ratios hold nearer equilibrium.
  - (b) Grey-radiation hybrid + A with the D3-type all-field ∇⁸ filter (6,000 d from the KHU end state, ~3 GPU-h), scored against GR-13 (Isca eddy 11.5 J/kg).
- **Note (found 2026-11-23): t00_offset was INACTIVE during days 0–1,500.** The runs started with T = reference, so the per-level offset C = 0 ("C 0.00..0.00" in the logs). It becomes active in the extension, which resumes with C = −520…391. Checked: global-mean T(p) over days 1,000–1,500 matches Isca to 0.06 K RMS (D1, D2, D3), and it evolves normally (not frozen). The L&S Newtonian relaxation pins the global mean, so the float32 deadband did not affect this comparison.

## EXTENSION to 2,500 d (2026-11-24): the EDDY result does NOT hold; the MEAN-FLOW result does
Window days 2,000–2,500 (D2 not extended). Isca oracle: 1.000.

| run | total KE (lvl/mass) | mean-flow KE | eddy KE | eddy / Isca (lvl/mass) | mean-flow / Isca (lvl/mass) | trend %/500 d |
|---|---|---|---|---|---|---|
| Isca | 214.97 / 89.00 | 212.82 / 88.36 | 2.15 / 0.64 | — | — | +8.7 |
| D1 paper high-wavenumber filter | 170.89 / 53.83 | 169.26 / 53.30 | 1.63 / 0.53 | 0.76 / 0.82 | 0.80 / **0.60** | +3.1 |
| D3 Isca-matched ∇⁸ | 222.21 / 89.17 | 220.80 / 88.69 | 1.41 / 0.48 | 0.66 / 0.76 | 1.04 / **1.00** | +9.7 |

- Eddy-KE ratios vs Isca now: D1 0.76/0.82, D3 0.66/0.76.
  - Half-window ratios swing widely (D1 0.67 → 0.28; D3 0.78 → 0.51), and the zonal-deviation KE gives D1 0.86, D3 0.64.
  - The eddy KE is only ~1 % of total KE in L&S mode B at T85, and its sampling variability between 250-d windows is a factor of ~2.
  - **So the 1,000–1,500-d verdicts (D1 DEFICIT, D3 MATCH) are NOT robust. L&S mode B T85 cannot discriminate the filters by eddy KE.**
- (Review: the deep mean-flow ratio is drifting (Isca +8.7 %/500 d vs D1 +3.1 %), so quote it as 'paper filter weaker than Isca and diverging (0.70 → 0.60)', not a fixed value.)
- ROBUST: the high-wavenumber filter controls the deep (mass-weighted) MEAN flow. D3 = Isca (1.00 in both windows); the paper filter gives 0.70 → 0.60 and is drifting further from Isca. D1's max |[ū]| is 146 vs Isca 125 m/s, so its jets are stronger locally but the deep flow is weaker.
- Per D52 ("if L&S goes badly, also compare KE in basic Held–Suarez"): proposing a pre-registered Held–Suarez comparison, where the eddies are a large fraction of KE (~50 %) and well sampled.
