"""Isca kappa/R (0.3034 / 3750) variant of run_column_model_diffusion_fixcheck.py: is the deep cool bias the adiabat?
column-model result that adding diffusion made the match to Isca 15-24 K
worse (column notebook section 4g)?

Radiation + convection + vertical diffusion (heat only, as in Isca's column
reference, rich_prandtl = 0), on Isca's vertical grid. Warm-started from
the converged radiation + convection column state on the same grid
(`dinosaur_column_CONV_full_ISCA_GRID_...`) and run 100,000 days, which is
enough for the diffusion adjustment; compare with Isca's column reference
`isca_data_intel/small_giant_planet_column_40_levels_3_bar_4.5_sh_lw_int_flux_del_int_flux_0.0`
(radiation + convection + diffusion, flux_heat_gp = 0).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# use the dinosaur package from this checkout, not the editable install
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import dinosaur
import jax
import jax.numpy as jnp
import numpy as np
import jupiter_column_model as jcm

units = dinosaur.scales.units
REDUCED_RADIUS = 25559e3 * units.m
REDUCED_OMEGA = 1.0124e-4 / units.s
REDUCED_GRAVITY = 7.77 * units.m / units.s**2
REDUCED_SCALE = dinosaur.scales.Scale(
    REDUCED_RADIUS, 1 / (2 * REDUCED_OMEGA), 1 * units.kilogram, 1 * units.degK
)


def isca_matched_boundaries(n, h):
  b = np.zeros(n + 1); b[n] = 1.0
  for i in range(1, n):
    b[i] = np.exp(-h * (n - i) / n)
  return b


def main():
  print(f'jax devices: {jax.devices()}; dinosaur from {dinosaur.__file__}', flush=True)
  physics_specs = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
      radius_si=REDUCED_RADIUS, angular_velocity_si=REDUCED_OMEGA,
      gravity_acceleration_si=REDUCED_GRAVITY, scale=REDUCED_SCALE,
      ideal_gas_constant_si=3750.0 * units.J / units.kg / units.degK,
      kappa_si=0.3034 * units.dimensionless,
  )
  lat = jcm.latitudes_from_grid(max_wavenumber=85, gaussian_nodes=64)
  vertical = dinosaur.sigma_coordinates.SigmaCoordinates(isca_matched_boundaries(40, 4.5))
  start = np.load(os.path.join(
      jcm.ANALYSIS_DATA_DIR,
      'dinosaur_column_CONV_full_ISCA_GRID_dt43200s_500000days.npz'))['final_temperature']
  final_T, _ = jcm.run_or_load_column_model(
      'dinosaur_column_CONV_DIFF_FIXED_ISCAKAPPA_ISCA_GRID_dt43200s_100000days_warm',
      physics_specs=physics_specs, lat=lat, layers=40, scale_heights=4.5,
      p0=3e5 * units.pascal, flux_heat_gp=5.7 * units.W / units.m**2,
      delta_int_flux=0.0 * units.W / units.m**2,
      dt_si=43200 * units.s, total_time_si=100_000 * units.day,
      save_every_si=5_000 * units.day,
      include_vertical_diffusion=True, include_convection=True,
      vertical_override=vertical, initial_temperature_field_nd=jnp.asarray(start),
  )
  print('final_T range', float(final_T.min()), float(final_T.max()), flush=True)
  print('done.', flush=True)


if __name__ == '__main__':
  main()
