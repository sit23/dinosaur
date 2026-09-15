"""Same as `run_column_model_del_flux_0.0.py`, but at *real* Jupiter
parameters instead of the reduced "small Jupiter" scaling used everywhere
else in this project so far -- Stephen's request (2026-09-11, before
heading away for the weekend): rule out the reduced-radius/gravity/omega
scaling itself as a source of the dinosaur-vs-Isca grey-radiation gap.

Isca already has a column-model reference at these exact real-Jupiter
constants: `isca_data_intel/dry_giant_planet_column_40_levels_3_bar_4.5_sh_
lw_int_flux_del_int_flux_0.0` (60 segments, 53,955 simulated days -- already
essentially exactly at the 5.7 W/m^2 TOA-balance target by the end, faster
than the small-Jupiter case reached at the same day count). Its physics
namelist (`diffusivity_nml`, `dry_convection_nml`, `two_stream_gray_rad_nml`)
is identical to the small-Jupiter reference -- only `constants_nml` (radius/
grav/omega) differs -- so this is a clean, direct scaling test, no new Isca
run needed.

Real-Jupiter constants below are read directly from that Isca run's own
`input.nml` (`constants_nml`), not from a generic "real Jupiter" reference,
so the comparison is exact:
  grav = 26.0 m/s^2 (Isca's own value; real Jupiter's is ~24.79, close but
    not identical -- match Isca's exact number rather than an independent
    source, since that's what the reference dataset actually used)
  omega = 1.76e-4 s^-1 (~1.74x the reduced case's 1.0124e-4)
  radius = 6.986e7 m (~2.73x the reduced case's 2.5559e7)

See `run_column_model_del_flux_0.0.py`'s docstring for why this is a
standalone script, not a notebook cell.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dinosaur
import jax
import jupiter_column_model as jcm

units = dinosaur.scales.units

REAL_RADIUS = 69860000.0 * units.m
REAL_OMEGA = 0.00017587 / units.s
REAL_GRAVITY = 26.0 * units.m / units.s**2
REAL_SCALE = dinosaur.scales.Scale(
    REAL_RADIUS, 1 / (2 * REAL_OMEGA), 1 * units.kilogram, 1 * units.degK
)

DT_SI = 43200 * units.s  # same validated timestep; convection tau unchanged.
TOTAL_DAYS = 500_000  # Isca's own real-Jupiter reference reached the target
# by day ~53,955 already (faster than the small-Jupiter case at the same day
# count) -- this is a generous upper bound, not a requirement to use it all.
SAVE_EVERY_DAYS = 5_000


def main():
  print(f'jax devices: {jax.devices()}', flush=True)

  physics_specs = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
      radius_si=REAL_RADIUS,
      angular_velocity_si=REAL_OMEGA,
      gravity_acceleration_si=REAL_GRAVITY,
      scale=REAL_SCALE,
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
      'dinosaur_column_real_jupiter_with_diffusion_dt43200s_500000days',
      include_vertical_diffusion=True,
      **common_kwargs,
  )
  print('with diffusion: final_T range', float(final_T.min()), float(final_T.max()), flush=True)

  print('--- no diffusion ---', flush=True)
  final_T_nodiff, _ = jcm.run_or_load_column_model(
      'dinosaur_column_real_jupiter_no_diffusion_dt43200s_500000days',
      include_vertical_diffusion=False,
      **common_kwargs,
  )
  print('no diffusion: final_T range', float(final_T_nodiff.min()), float(final_T_nodiff.max()), flush=True)

  print('done.', flush=True)


if __name__ == '__main__':
  main()
