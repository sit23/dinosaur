"""Stage-0 check of the time step assumed in the cost table: does the paper
configuration at REAL Jupiter parameters run stably at T85 with dt = 20 min
(the CFL-based estimate)?

Real Jupiter radius/rotation/gravity (dinosaur defaults), Isca's kappa and R,
grey radiation + dry convection + drag (zero_eq_drag=True), 40 levels on
Isca's grid, 3 bar, per-field diffusion. Starts at rest from the
cos-weighted global-mean T(p) of Isca's col_240_0.0.nc (a small-Jupiter
profile, used here only as a reasonable start). Prints max |u| and the
zonal Courant number per chunk. Partial evidence only: winds keep growing
for ~10^4 days, so a short run cannot prove long-term stability.

Usage: python run_real_jupiter_t85_dt_check.py DAYS DT_MINUTES
"""

import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import dinosaur
import jax
import numpy as np
import xarray as xr
import jupiter_gcm_utils as jgu

units = dinosaur.scales.units
DAYS, DT_MIN = int(sys.argv[1]), float(sys.argv[2])
P0 = 3e5 * units.pascal
ISCA_IC_FILE = ('/home/links/sit204/Isca/exp/moist_giant_planet/column_version/'
                'mk4/int_flux_sweep/lw_int_flux/input/col_240_0.0.nc')
DRAG_KWARGS = {'kf': 1 / (10 * units.day), 'sigma_b': 0.85, 'zero_eq_drag': True,
               'rc': 0.84, 'do_energy_conserv_ray': True}
EXP_NAME = f'real_jupiter_t85_dtcheck_dt{DT_MIN:g}min'
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs', EXP_NAME)


def isca_matched_boundaries(n, h):
  b = np.zeros(n + 1); b[n] = 1.0
  for i in range(1, n):
    b[i] = np.exp(-h * (n - i) / n)
  return b


def main():
  coords = dinosaur.coordinate_systems.CoordinateSystem(
      horizontal=dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=85, gaussian_nodes=64),
      vertical=dinosaur.sigma_coordinates.SigmaCoordinates(isca_matched_boundaries(40, 4.5)),
  )
  physics_specs = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
      ideal_gas_constant_si=3750.0 * units.J / units.kg / units.degK,
      kappa_si=0.3034 * units.dimensionless,
  )
  state, ref_temps, orography = jgu.initial_state(coords, physics_specs, p0=P0)
  ic = xr.open_dataset(ISCA_IC_FILE, decode_times=False)
  w = np.cos(np.deg2rad(ic.lat.values))
  t_gm = (ic['t'].mean('lon').values * w).sum(1) / w.sum()
  _, sin_lat = coords.horizontal.nodal_mesh
  t_nd = physics_specs.nondimensionalize(t_gm * units.degK)[:, None, None] * np.ones((1,) + sin_lat.shape)
  state = dataclasses.replace(state, temperature_variation=coords.horizontal.to_modal(
      (t_nd - np.asarray(ref_temps)[:, None, None]).astype(np.float32)))
  equations = jgu.build_model_equations(
      'grey_radiation', coords, physics_specs, ref_temps, orography, P0, drag_kwargs=DRAG_KWARGS)
  dx_km = 2 * np.pi * 71492.0 / 256
  print(f'real Jupiter T85, dt={DT_MIN} min, grid spacing {dx_km:.0f} km; dinosaur from {dinosaur.__file__}', flush=True)
  jgu.run_integration_chunked(
      equations, coords, physics_specs, state, ref_temps,
      output_dir=OUTPUT_DIR, exp_name=EXP_NAME, dt_si=DT_MIN * units.minute,
      save_every=10 * units.day, checkpoint_every=50 * units.day,
      total_time=DAYS * units.day, filter_type='per_field_diffusion', resume=True,
  )


if __name__ == '__main__':
  main()
