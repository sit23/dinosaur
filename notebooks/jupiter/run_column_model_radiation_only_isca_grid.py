"""Confirmatory test (2026-09-30): does matching Isca's *exact* vertical
sigma-grid construction close the pure-radiation-only column bias?

Root-cause finding: dinosaur's `SigmaCoordinates.equidistant_log` builds
`np.linspace(-scale_heights, 0, layers, endpoint=True)` (dividing the span
into `layers-1` intervals), while Isca's `compute_uneven_sigma` (with
`surf_res=1.0`, which makes `exponent` completely inert) uses
`zeta=(N-k+1)/N` (dividing by `N`=`layers`). Algebraically these reduce to
`exp(-scale_heights*(N-i)/(N-1))` (dinosaur) vs `exp(-scale_heights*(N-i)/N)`
(Isca) for interior boundaries -- a genuine, confirmed-to-5-decimal-places
grid-construction mismatch (~10% sigma difference in the upper atmosphere
at 40 levels), not a physics difference. Since LW optical depth is a
power-law in pressure and the two-stream recurrence compounds sequentially
down the column, this plausibly explains the whole observed bias (grows
with depth, doesn't improve with resolution since the mismatch shrinks only
as ~1/N).

This script builds a `SigmaCoordinates` using Isca's *exact* boundary
formula (via `run_column_model`'s new `vertical_override` parameter) and
reruns the radiation-only column comparison. Only fixes the half-level
*placement* mismatch -- NOT the separate, also-confirmed top-layer *center*
convention difference (dinosaur: arithmetic mean of adjacent boundaries,
ratio 0.5; Isca: log-mean-to-vacuum formula, ratio 1/e -- `SigmaCoordinates
.centers` always uses the arithmetic-mean convention regardless of the
boundaries supplied, so that second effect isn't tested here).
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dinosaur
import jax
import numpy as np
import jupiter_column_model as jcm

units = dinosaur.scales.units

REDUCED_RADIUS = 25559e3 * units.m
REDUCED_OMEGA = 1.0124e-4 / units.s
REDUCED_GRAVITY = 7.77 * units.m / units.s**2
REDUCED_SCALE = dinosaur.scales.Scale(
    REDUCED_RADIUS, 1 / (2 * REDUCED_OMEGA), 1 * units.kilogram, 1 * units.degK
)

DT_SI = 43200 * units.s
TOTAL_DAYS = 500_000
SAVE_EVERY_DAYS = 5_000

LAYERS = 40
SCALE_HEIGHTS = 4.5


def isca_matched_boundaries(layers: int, scale_heights: float) -> np.ndarray:
  """Isca's `compute_uneven_sigma` (surf_res=1.0) boundary formula, exactly."""
  n = layers
  boundaries = np.zeros(n + 1)
  boundaries[0] = 0.0
  boundaries[n] = 1.0
  for i in range(1, n):
    boundaries[i] = np.exp(-scale_heights * (n - i) / n)
  return boundaries


def main():
  print(f'jax devices: {jax.devices()}', flush=True)

  physics_specs = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
      radius_si=REDUCED_RADIUS,
      angular_velocity_si=REDUCED_OMEGA,
      gravity_acceleration_si=REDUCED_GRAVITY,
      scale=REDUCED_SCALE,
  )
  lat = jcm.latitudes_from_grid(max_wavenumber=85, gaussian_nodes=64)
  print(f'n_lat = {lat.shape[0]}', flush=True)

  boundaries = isca_matched_boundaries(LAYERS, SCALE_HEIGHTS)
  vertical = dinosaur.sigma_coordinates.SigmaCoordinates(boundaries)
  print(f'isca-matched boundaries[:5] = {boundaries[:5]}', flush=True)
  print(f'dinosaur equidistant_log boundaries[:5] = '
        f'{dinosaur.sigma_coordinates.SigmaCoordinates.equidistant_log(LAYERS, SCALE_HEIGHTS).boundaries[:5]}',
        flush=True)

  final_T, _ = jcm.run_or_load_column_model(
      'dinosaur_column_radiation_only_ISCA_GRID_dt43200s_500000days',
      physics_specs=physics_specs,
      lat=lat,
      layers=LAYERS,
      scale_heights=SCALE_HEIGHTS,
      p0=3e5 * units.pascal,
      flux_heat_gp=5.7 * units.W / units.m**2,
      delta_int_flux=0.0 * units.W / units.m**2,
      dt_si=DT_SI,
      total_time_si=TOTAL_DAYS * units.day,
      save_every_si=SAVE_EVERY_DAYS * units.day,
      include_vertical_diffusion=False,
      include_convection=False,
      vertical_override=vertical,
  )
  print('radiation-only, Isca-matched grid: final_T range', float(final_T.min()), float(final_T.max()), flush=True)
  print('done.', flush=True)


if __name__ == '__main__':
  main()
