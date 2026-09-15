"""Runs the dinosaur column model (radiation + convection [+ diffusion]),
with and without the new vertical-diffusion term, matching Isca's
`small_giant_planet_column_40_levels_3_bar_4.5_sh_lw_int_flux_del_int_flux_0.0`
reference dataset (`delta_int_flux=0.0`, uniform internal flux).

Deliberately a standalone script, not a notebook cell -- following the same
pattern as every other GPU run in this project (`run_lian_showman_mode*_
t170_1000day.py`, `run_grey_radiation_t85_1000day.py`): the *execution*
happens as its own `python` process, logged to a file, checkable mid-run;
`column_model_results_log.ipynb` then only ever *loads* the cached results
this script writes (via `jupiter_column_model.run_or_load_column_model`,
the same function both use) and does analysis/plotting, never the
integration itself. An earlier version of this had the integration running
inside notebook cells via `jupyter nbconvert --execute`, which meant no way
to check progress mid-run and, worse, no way to add a new downstream
analysis (e.g. a different latitude) without re-running the whole ~2-3h
notebook from scratch every time.

Run: python3 run_column_model_del_flux_0.0.py > column_model_run.log 2>&1
(from notebooks/jupiter/, `dino` conda env). Takes roughly 70-90 minutes per
case (with/without diffusion) at the validated dt=43200s -- see
`column_model_results_log.ipynb` section 4a for the timestep-validation
sweep that established this is safe.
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

DT_SI = 43200 * units.s  # validated: matches Isca's own column-model choice.
TOTAL_DAYS = 500_000  # well past Isca's 216,000-day reference run.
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

  common_kwargs = dict(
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
  )

  print('--- with diffusion ---', flush=True)
  final_T, _ = jcm.run_or_load_column_model(
      'dinosaur_column_with_diffusion_dt43200s_500000days',
      include_vertical_diffusion=True,
      **common_kwargs,
  )
  print('with diffusion: final_T range', float(final_T.min()), float(final_T.max()), flush=True)

  print('--- no diffusion ---', flush=True)
  final_T_nodiff, _ = jcm.run_or_load_column_model(
      'dinosaur_column_no_diffusion_dt43200s_500000days',
      include_vertical_diffusion=False,
      **common_kwargs,
  )
  print('no diffusion: final_T range', float(final_T_nodiff.min()), float(final_T_nodiff.max()), flush=True)

  print('done.', flush=True)


if __name__ == '__main__':
  main()
