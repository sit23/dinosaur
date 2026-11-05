"""T85 grey radiation + drag (zero_eq_drag=True), started from the same
spun-up state Isca's reference used, on Isca's vertical grid.

Every earlier dinosaur 3D run started from an isothermal 288 K rest state
(`jgu.initial_state`) and was still cooling ~1 K/1000 days at day 25,000
(TOA OLR - SW = 9.97 W/m^2 against an equilibrium of 5.7). Isca's reference
started from `col_240_0.0.nc` (its spun-up column run) and stays within
0.4 K of it for 27,000 days. Starting dinosaur from that same field means a
remaining gap reflects the models, not the spin-up.

Differs from `run_grey_radiation_t85_drag_zeroeq_del_flux_0.0.py` only in:
  - vertical grid: Isca's `compute_uneven_sigma` boundaries (surf_res=1);
  - initial temperature: the cos(lat)-weighted global-mean T(p) of the IC
    file, horizontally uniform. Winds start at rest; the small random
    surface-pressure perturbation from `jgu.initial_state` is kept.

Why the global mean and not the full zonal-mean field: starting from rest
with Isca's full equator-pole gradient blew up (~400 m/s winds by day 10,
NaN by day 20-30) at both dt=10 min and dt=2.5 min. Isca survives the same
start thanks to damping dinosaur lacks (0.5-day top sponge above 0.16 bar,
vertical diffusion). A horizontally uniform start keeps the stable
behaviour of the old 288 K isothermal start but with the right vertical
structure and energy content, which is what removes the slow deep cooling.

Two phases, so a spin-up can use its own timestep if ever needed:

  python run_grey_radiation_t85_drag_zeroeq_iscaIC.py spinup DAYS DT_MINUTES
      starts from the Isca IC (experiment name suffixed `_spinup`);
  python run_grey_radiation_t85_drag_zeroeq_iscaIC.py main DAYS
      dt=10 min, starts from the spin-up phase's final checkpoint.

Both resume from their own checkpoint, so either phase can be extended.
"""

import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dinosaur
import jax
import numpy as np
import xarray as xr
import jupiter_gcm_utils as jgu

units = dinosaur.scales.units

PHASE = sys.argv[1]
if PHASE not in ('spinup', 'main'):
  raise ValueError(f'phase must be spinup or main, got {PHASE!r}')
TOTAL_TIME = int(sys.argv[2]) * units.day
DT = (float(sys.argv[3]) if PHASE == 'spinup' else 10.0) * units.minute

MAX_WAVENUMBER = 85
GAUSSIAN_NODES = 64
LAYERS = 40
SCALE_HEIGHTS = 4.5
P0 = 3e5 * units.pascal
SAVE_EVERY = 10 * units.day
CHECKPOINT_EVERY = (10 if PHASE == 'spinup' else 50) * units.day

ISCA_IC_FILE = ('/home/links/sit204/Isca/exp/moist_giant_planet/column_version/'
                'mk4/int_flux_sweep/lw_int_flux/input/col_240_0.0.nc')

DRAG_KWARGS = {
    'kf': 1 / (10 * units.day),
    'sigma_b': 0.85,
    'zero_eq_drag': True,
    'rc': 0.84,
    'do_energy_conserv_ray': True,
}

REDUCED_RADIUS = 25559e3 * units.m
REDUCED_OMEGA = 1.0124e-4 / units.s
REDUCED_GRAVITY = 7.77 * units.m / units.s**2
REDUCED_SCALE = dinosaur.scales.Scale(
    REDUCED_RADIUS, 1 / (2 * REDUCED_OMEGA), 1 * units.kilogram, 1 * units.degK
)

BASE_NAME = 'grey_radiation_t85_drag_zeroeq_iscagrid_iscaIC_3bar_del_flux_0.0'
EXP_NAME = BASE_NAME + ('_spinup' if PHASE == 'spinup' else '')
RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')
OUTPUT_DIR = os.path.join(RUNS, EXP_NAME)
SPINUP_CHECKPOINT = os.path.join(
    RUNS, BASE_NAME + '_spinup', BASE_NAME + '_spinup_checkpoint.npz'
)


def isca_matched_boundaries(n, scale_heights):
  b = np.zeros(n + 1)
  b[n] = 1.0
  for i in range(1, n):
    b[i] = np.exp(-scale_heights * (n - i) / n)
  return b


def isca_ic_state(state, coords, physics_specs, ref_temps):
  """Replaces the temperature with the zonal mean of the Isca IC file."""
  ic = xr.open_dataset(ISCA_IC_FILE, decode_times=False)
  sigma_ic = ic['phalf'].values / ic['phalf'].values[-1]
  if not np.allclose(sigma_ic, coords.vertical.boundaries, atol=1e-6):
    raise ValueError('IC file vertical grid differs from the Isca-matched boundaries')
  t_zm = ic['t'].mean('lon').values  # [pfull, lat], K
  _, sin_lat = coords.horizontal.nodal_mesh  # [lon, lat]
  w = np.cos(np.deg2rad(ic.lat.values))
  t_gm = (t_zm * w[None, :]).sum(1) / w.sum()  # [pfull]
  t_nodes = np.broadcast_to(t_gm[:, None], (LAYERS, sin_lat.shape[1]))
  t_nodal_nd = np.broadcast_to(
      physics_specs.nondimensionalize(t_nodes * units.degK)[:, None, :],
      (LAYERS,) + sin_lat.shape,
  )
  t_var_nodal = (t_nodal_nd - np.asarray(ref_temps)[:, None, None]).astype(np.float32)
  state = dataclasses.replace(
      state, temperature_variation=coords.horizontal.to_modal(t_var_nodal)
  )
  roundtrip = np.asarray(coords.horizontal.to_nodal(state.temperature_variation))
  scale_k = float(physics_specs.dimensionalize(1.0, units.degK).magnitude)
  print(f'IC: T {t_nodes.min():.1f}-{t_nodes.max():.1f} K; spectral round-trip '
        f'max error {np.abs(roundtrip - t_var_nodal).max() * scale_k:.3f} K', flush=True)
  return state


def main():
  print(f'jax devices: {jax.devices()}; phase={PHASE}, dt={DT}', flush=True)

  horizontal = dinosaur.spherical_harmonic.Grid.construct(
      max_wavenumber=MAX_WAVENUMBER, gaussian_nodes=GAUSSIAN_NODES
  )
  vertical = dinosaur.sigma_coordinates.SigmaCoordinates(
      isca_matched_boundaries(LAYERS, SCALE_HEIGHTS)
  )
  coords = dinosaur.coordinate_systems.CoordinateSystem(
      horizontal=horizontal, vertical=vertical
  )
  physics_specs = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
      radius_si=REDUCED_RADIUS,
      angular_velocity_si=REDUCED_OMEGA,
      gravity_acceleration_si=REDUCED_GRAVITY,
      scale=REDUCED_SCALE,
  )

  state, ref_temps, orography = jgu.initial_state(coords, physics_specs, p0=P0)
  if PHASE == 'main':
    state, meta = jgu.load_checkpoint(SPINUP_CHECKPOINT)
    print(f"main phase: starting from spin-up checkpoint after "
          f"{meta['chunks_completed'] * meta['checkpoint_every_days']:.0f} days", flush=True)
  else:
    state = isca_ic_state(state, coords, physics_specs, ref_temps)

  equations = jgu.build_model_equations(
      'grey_radiation', coords, physics_specs, ref_temps, orography, P0,
      drag_kwargs=DRAG_KWARGS,
  )

  jgu.run_integration_chunked(
      equations,
      coords,
      physics_specs,
      state,
      ref_temps,
      output_dir=OUTPUT_DIR,
      exp_name=EXP_NAME,
      dt_si=DT,
      save_every=SAVE_EVERY,
      checkpoint_every=CHECKPOINT_EVERY,
      total_time=TOTAL_TIME,
      filter_type='per_field_diffusion',
      resume=True,
  )


if __name__ == '__main__':
  main()
