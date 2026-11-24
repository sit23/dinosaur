# Held–Suarez T42 recheck: RESULT (2026-11-24; analyse_hs.py). Pre-registered in PREREG_HS.md
Window days 200–1,200 (200 five-day snapshots; halves 200–700, 700–1,200). KE in J/kg, lvl / mass-weighted, cos-lat.

| run | total KE (time-mean of u²) | mean-flow KE | eddy KE | eddy / Isca (full; halves) | mean-flow / Isca (full; halves) | max [ū] |
|---|---|---|---|---|---|---|
| Isca (every-step u²) | 146.46 / 129.80 | 75.57 / 60.25 | 70.89 / 69.55 | — | — | 33.3 m/s at 40° |
| H1 hybrid, paper high-wavenumber filter | 134.64 / 117.47 | 79.13 / 63.84 | 55.51 / 53.64 | 0.78/0.77; 0.76/0.74, 0.81/0.80 | 1.05/1.06; 1.07/1.09, 1.02/1.03 | 33.1 at 46° |
| H3 hybrid, Isca-matched ∇⁸ | 149.58 / 131.41 | 76.30 / 59.58 | 73.27 / 71.83 | **1.03/1.03; 1.01/1.01, 1.06/1.06** | **1.01/0.99; 1.01/1.00, 1.02/0.97** | 33.4 at 38° |

- **Checks:**
  - Isca snapshot oracle: 1.000.
  - Isca halves: eddy 71.9 vs 68.2 (5 % apart, < 20 %, so the window is adequate).
  - Isca eddy fraction: 48 % (≥ 10 %, setup OK).
  - dino t00 offset: C = 0 for days 0–200, active afterwards (C = −312…−7).
- **Pre-registered verdicts:**
  - H3: MATCH (eddy and mean flow within ±20 % in both halves, in fact within 6 %).
  - H1: PARTIAL. Eddy is 0.74–0.81 (MATCH needs ≥ 0.8 in both halves; DEFICIT needs < 0.7). The mean flow is within 10 %. The jet maximum sits ~6° poleward (46° vs 40°; the H3 maximum is at 38° in the S hemisphere).
- **Reading (no mechanism; needs Stephen):**
  - With an Isca-matched all-field ∇⁸ high-wavenumber filter, dinosaur's hybrid core reproduces Isca's Held–Suarez KE partition (eddy and mean flow) to within ~5 %.
  - The paper per-field filter (div ∇² 2 h, vor ∇⁴ 12 h, T ∇⁴ 24 h) removes ~22 % of the eddy KE and shifts the jet poleward.
  - This is consistent with L&S (the paper filter weakens the deep mean flow; ∇⁸ matches) and indicates the dycore itself is sound.
  - The grey-radiation eddy deficit (×0.3) is larger than the HS filter effect (×0.78), so the filter is likely part of it, not necessarily all. The grey-radiation ∇⁸ test is the direct check (requested).
