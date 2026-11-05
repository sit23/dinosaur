"""Isca-matched-grid variant of the shallow_domain test (2026-10-09,
Stephen's question) -- see `run_column_model_radiation_only_zero_internal_
flux_isca_grid.py`'s docstring for the full rationale (boundary
*placement* mismatch vs. the already-fixed layer-center *labeling*
mismatch). This case had the largest remaining top-level residual in
notebook section 12 (max 1.77K) since its single top layer is a larger
fraction of the shrunk 1-bar domain, making it the most sensitive test of
whether boundary placement explains the rest of it.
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
NEW_P0 = 1e5 * units.pascal


def isca_matched_boundaries(layers: int, scale_heights: float) -> np.ndarray:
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

  final_T, _ = jcm.run_or_load_column_model(
      'dinosaur_column_radiation_only_SHALLOW_1BAR_ISCA_GRID_dt43200s_500000days',
      physics_specs=physics_specs,
      lat=lat,
      layers=LAYERS,
      scale_heights=SCALE_HEIGHTS,
      p0=NEW_P0,
      tau_reference_pressure=3e5 * units.pascal,
      flux_heat_gp=5.7 * units.W / units.m**2,
      delta_int_flux=0.0 * units.W / units.m**2,
      dt_si=DT_SI,
      total_time_si=TOTAL_DAYS * units.day,
      save_every_si=SAVE_EVERY_DAYS * units.day,
      include_vertical_diffusion=False,
      include_convection=False,
      vertical_override=vertical,
  )
  print('shallow domain, Isca-matched grid: final_T range', float(final_T.min()), float(final_T.max()), flush=True)
  print('done.', flush=True)


if __name__ == '__main__':
  main()
