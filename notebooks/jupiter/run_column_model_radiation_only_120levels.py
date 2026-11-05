"""Stephen's suggestion (2026-09-30), third diagnostic for the
pure-radiation-only column bias (RMS 18.7K/max 44.7K -- see
`run_column_model_radiation_only_del_flux_0.0.py`): **120 levels instead of
40** (everything else, including `scale_heights=4.5`, unchanged), motivated
by Stephen's own historical experience -- he originally changed Isca's
two-stream *integration method* after finding exactly this kind of
deep-atmosphere-not-hot-enough discrepancy between two runs at different
vertical discretizations. If the bias shrinks substantially at 120 levels,
that points at vertical discretization order (of the two-stream flux
recurrence specifically) as the driver, independent of the zero-internal
-flux/zero-SW-absorption tests.

Same small-Jupiter reduced-radius parameters, 3bar/`scale_heights=4.5`
grid as every other run in this investigation, only `layers` changed.
Compare against `column_radiation_only_120levels_small_planet.py` on the
Isca side (`num_levels=120`).
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dinosaur
import jax
import jupiter_column_model as jcm

units = dinosaur.scales.units

REDUCED_RADIUS = 25559e3 * units.m
REDUCED_OMEGA = 1.0124e-4 / units.s
REDUCED_GRAVITY = 7.77 * units.m / units.s**2
REDUCED_SCALE = dinosaur.scales.Scale(
    REDUCED_RADIUS, 1 / (2 * REDUCED_OMEGA), 1 * units.kilogram, 1 * units.degK
)

DT_SI = 43200 * units.s  # validated column-model timestep, see column_model_results_log.
TOTAL_DAYS = 500_000
SAVE_EVERY_DAYS = 5_000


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

  final_T, _ = jcm.run_or_load_column_model(
      'dinosaur_column_radiation_only_120LEVELS_dt43200s_500000days',
      physics_specs=physics_specs,
      lat=lat,
      layers=120,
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
  print('radiation-only, 120 levels: final_T range', float(final_T.min()), float(final_T.max()), flush=True)
  print('done.', flush=True)


if __name__ == '__main__':
  main()
