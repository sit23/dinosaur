# Atmospheric heat transport (AHT) in dinosaur: method and closure (2026-11-10)

Code: `aht_dinosaur.py` (direct + implied transport), `aht_budget.py` (budget closure).
Method: as the aht stream's Isca C1 analysis. h = cp T + Φ + KE on sigma levels.
Mass-weighted window means over instantaneous 10-day snapshots give
total = MMC + stationary eddies (SE) + transient eddies (TE), exact to round-off.
The zonal-mean column-mass correction is kept in MMC.
Implied transport = cumulative integral of (TOA net down + F_int).
With the upward_lw_bc internal flux and zero bottom albedo, the bottom
boundary passes exactly F_int, so this is the full column radiative heating.

## 40k run (small Jupiter, eq drag off; days 37,200–39,700, 250 snapshots)
- Offline global TOA net −5.70 W/m², matching the model.
- Peaks: TE 3.27 PW at ±36°, MMC ~1 PW (equatorward, tropics), SE ≤ 0.08 PW.
- TE in split halves: 3.30 vs 3.21 PW, so 10-day snapshots are enough for the sweep.
- Direct vs radiation-implied: peak 3.24 PW at 36° vs 2.94 at 40°; RMS 0.20 PW, max 0.62 PW.

## Closing the gap (aht_budget.py, 50 snapshots)
| implied from | direct − implied RMS | max |
|---|---|---|
| radiation only | 0.198 PW | 0.616 PW |
| radiation + T-filter heating | **0.109 PW** | **0.227 PW** |
| + KE-filter loss | 0.177 PW | 0.337 PW |
| radiation + both, no mass correction | 0.200 PW | 0.437 PW |

- **The del⁴ temperature filter (24 h) is a real horizontal heat transport.**
  It carries ±0.3–0.55 PW near the jets: −0.34 PW at 30°, +0.35 PW at 36°.
  This explains the "wiggle" mismatch between direct and implied transport.
  For the paper, report direct dynamical AHT, filter AHT, and radiation-implied AHT.
- The mass correction is not the cause: without it the residual stays at about 0.2 PW.
- **Open:** the vorticity/divergence filters remove ~1.2 W/m² of KE globally
  without returning it as heat. That is about 20 % of F_int. Yet the
  global budget closes (TOA ≈ 0, storage −0.14 W/m²), so an equivalent
  energy source must exist elsewhere, possibly the dycore's own energy
  non-conservation. This doesn't affect the transport shape, because global
  means are removed. It matters for an energy-budget paper; options are to
  return the filter's KE loss as heat, or to quantify the dycore source.
- Remaining residual ≤ 0.23 PW (~8 % of the peak) after the T filter.

## Drag-everywhere run (days 12,500–15,000)
TOA net −5.65 W/m² (+0.05 W/m² still being taken up). Peaks: TE 3.49 PW at
36°, MMC 0.39–0.46 PW at 13°. Direct vs radiation-only implied: RMS 0.12 PW,
max 0.52 PW.

## Deferred (director, 2026-11-10)
- Filter KE loss (~1.2 W/m²): not fixed now. Later option: return the
  vorticity/divergence filters' KE loss as heat, as the energy-conserving
  drag does. That would make the model's energy budget close by construction.
