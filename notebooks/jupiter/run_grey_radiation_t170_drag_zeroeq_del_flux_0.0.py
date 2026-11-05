"""Same as `run_grey_radiation_t170_del_flux_0.0.py` (T170, 3 bar, del_flux=
0.0, per_field_diffusion filter, no vertical diffusion), plus Isca's
near-surface Rayleigh drag (`dinosaur.rayleigh_bottom_drag.RayleighBottomDrag`),
`zero_eq_drag=True` -- matching `run_grey_radiation_t85_drag_zeroeq_del_flux
_0.0.py`'s config exactly, just at doubled horizontal resolution.

Context (Stephen, 2026-09-25/26): the original T170 run (no drag) crashed
with a sudden, total NaN blowup at day 11,600/25,000, right after a notably
large, sustained eddy-KE episode -- in hindsight plausibly a runaway
eddy-driven jet acceleration with nothing to bleed off the momentum, since
that run (like every grey-radiation script before this week) had no drag or
sponge term of any kind. The T85 drag comparison this week found the
Isca-matching `zero_eq_drag=True` config substantially closes the KE/wind
gap with Isca's reference (domain-mean KE 1052 -> 253 at equilibrium, vs.
Isca's own 293) without crashing -- this run tests both threads at once:
does the same drag prevent T170's crash, and does it help there too.

Launched once the T85 drag runs (Phase 1/2 of this week's plan) completed
cleanly -- Phase 1 validation solid enough to commit to this, per Stephen's
"make your best choice at decision points" while he's away teaching.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dinosaur
import jax
import jupiter_gcm_utils as jgu

units = dinosaur.scales.units

MAX_WAVENUMBER = 170
GAUSSIAN_NODES = 128
LAYERS = 40
SCALE_HEIGHTS = 4.5
P0 = 3e5 * units.pascal
DT = 2.5 * units.minute
SAVE_EVERY = 10 * units.day
CHECKPOINT_EVERY = 50 * units.day
TOTAL_TIME = 25000 * units.day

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

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'runs',
    'grey_radiation_t170_drag_zeroeq_3bar_del_flux_0.0',
)
EXP_NAME = 'grey_radiation_t170_drag_zeroeq_3bar_del_flux_0.0'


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
