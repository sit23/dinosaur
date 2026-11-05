"""Same as `run_grey_radiation_t85_drag_zeroeq_del_flux_0.0.py`, except
`zero_eq_drag=False`: Isca's near-surface Rayleigh drag applied uniformly at
all latitudes (including the equator), rather than switched off within
~32.9 degrees of the equator. Isca's complementary namelist option
(`rayleigh_bottom_drag_nml: zero_eq_drag=.false.`) -- see that script's and
`dinosaur/rayleigh_bottom_drag.py`'s docstrings for full context.

Compare against: the `zero_eq_drag=True` sibling run (isolates the
equatorial on/off choice specifically); the no-drag baseline; and Isca's new
`zero_eq_drag=False` run (the matched cross-codebase comparison for this
variant).
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dinosaur
import jax
import jupiter_gcm_utils as jgu

units = dinosaur.scales.units

MAX_WAVENUMBER = 85
GAUSSIAN_NODES = 64
LAYERS = 40
SCALE_HEIGHTS = 4.5
P0 = 3e5 * units.pascal
DT = 10 * units.minute
SAVE_EVERY = 10 * units.day
CHECKPOINT_EVERY = 50 * units.day
TOTAL_TIME = 25000 * units.day

DRAG_KWARGS = {
    'kf': 1 / (10 * units.day),
    'sigma_b': 0.85,
    'zero_eq_drag': False,
    'do_energy_conserv_ray': True,
}

REDUCED_RADIUS = 25559e3 * units.m
REDUCED_OMEGA = 1.0124e-4 / units.s
REDUCED_GRAVITY = 7.77 * units.m / units.s**2
REDUCED_SCALE = dinosaur.scales.Scale(
    REDUCED_RADIUS, 1 / (2 * REDUCED_OMEGA), 1 * units.kilogram, 1 * units.degK
)

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'runs',
    'grey_radiation_t85_drag_full_3bar_del_flux_0.0',
)
EXP_NAME = 'grey_radiation_t85_drag_full_3bar_del_flux_0.0'


def main():
  print(f'jax devices: {jax.devices()}', flush=True)

  horizontal = dinosaur.spherical_harmonic.Grid.construct(
      max_wavenumber=MAX_WAVENUMBER, gaussian_nodes=GAUSSIAN_NODES
  )
  vertical = dinosaur.sigma_coordinates.SigmaCoordinates.equidistant_log(
      LAYERS, SCALE_HEIGHTS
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
