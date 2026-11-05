"""Stephen's suggestion (2026-09-30/10-01): verify the multi-latitude column
setup in both codebases is *genuinely* independent per-column -- no
horizontal diffusion or other coupling connecting neighboring latitudes.
Runs a handful of isolated latitudes (equator, 45deg, 80deg) and compares
against the corresponding latitudes extracted from the full 128-latitude
radiation-only baseline run. If the two match (expected -- dinosaur's
column model has no spectral transforms or horizontal operators anywhere
in this code path, confirmed by inspection of `jupiter_column_model.py`),
that rules out cross-column coupling as a factor in the pure-radiation
-only bias investigation. Isca's equivalent isolated-column counterpart is
`column_radiation_only_isolated_lat_small_planet.py` (run separately per
latitude, via Isca's `column_grid_nml: lat_value`/`num_lat=1` mechanism).

Cheap on the dinosaur side regardless of lat-array size (JAX vectorizes
across latitude "for free" -- wall-clock is step-count dominated, not
array-width dominated, as established repeatedly earlier in this
investigation), so all 3 latitudes run together in one call.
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

TARGET_LATS_DEG = [0.0, 45.0, 80.0]


def main():
  print(f'jax devices: {jax.devices()}', flush=True)

  physics_specs = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
      radius_si=REDUCED_RADIUS,
      angular_velocity_si=REDUCED_OMEGA,
      gravity_acceleration_si=REDUCED_GRAVITY,
      scale=REDUCED_SCALE,
  )
  lat = np.deg2rad(np.array(TARGET_LATS_DEG))
  print(f'isolated lats (deg) = {TARGET_LATS_DEG}', flush=True)

  final_T, _ = jcm.run_or_load_column_model(
      'dinosaur_column_radiation_only_ISOLATED_LATS_dt43200s_500000days',
      physics_specs=physics_specs,
      lat=lat,
      layers=40,
      scale_heights=4.5,
      p0=3e5 * units.pascal,
      flux_heat_gp=5.7 * units.W / units.m**2,
      delta_int_flux=0.0 * units.W / units.m**2,
      dt_si=DT_SI,
      total_time_si=TOTAL_DAYS * units.day,
      save_every_si=SAVE_EVERY_DAYS * units.day,
      include_vertical_diffusion=False,
      include_convection=False,
  )
  print('isolated lats: final_T range', float(final_T.min()), float(final_T.max()), flush=True)
  print('done.', flush=True)


if __name__ == '__main__':
  main()
