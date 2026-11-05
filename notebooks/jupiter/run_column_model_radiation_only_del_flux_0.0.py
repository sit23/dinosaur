"""Runs dinosaur's column model with *only* the grey-radiation scheme --
no dry convection, no vertical diffusion -- across the full native latitude
array (64 Gaussian latitudes, matching the T85 grid), to compare directly
against an equivalent Isca column run.

Context (Stephen, 2026-09-28): with everything else stripped away (no
diffusion, no drag, no convection scheme), the two codebases' grey-radiation
schemes should match very closely -- both in vertical structure at a given
latitude, and in how that structure varies *across* latitude (the previous
column-model comparisons in `column_model_results_log.ipynb` always included
convection, and used a single reference config rather than resolving the
latitude dependence explicitly).

`GiantPlanetGreyRadiation` (like Isca's `two_stream_gray_rad`) *is*
latitude-dependent even for the uniform-internal-flux (`delta_int_flux=0.0`)
case, via `insolation = (solar_constant/pi) * cos(lat)` (`jupiter_column_
model.run_column_model`) -- so real latitudinal structure is expected here,
not a degenerate all-latitudes-identical test.

Same small-Jupiter reduced-radius parameters and 3 bar/40-level/
scale_heights=4.5 vertical grid as every other run in this week's drag
investigation, for direct comparability. Compare against
`run_isca_column_radiation_only.py`'s equivalent Isca run.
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
      'dinosaur_column_radiation_only_dt43200s_500000days',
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
  print('radiation-only: final_T range', float(final_T.min()), float(final_T.max()), flush=True)
  print('done.', flush=True)


if __name__ == '__main__':
  main()
