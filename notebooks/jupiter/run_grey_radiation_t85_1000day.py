"""Full 1000-day grey-radiation + dry-convection Jupiter GCM run at T85,
reduced-radius ("small Jupiter") parameters -- Phase 2 of
WEEK_PLAN_2026-08-28.md.

Follows `run_grey_radiation_t85_smoketest.py`'s 20-day smoke test, which
completed cleanly: all finite throughout, no sign of the known Isca
`giant_planet` cold-start blow-up (max |u| and KE both *decayed* smoothly
from the initial random perturbation, 8.9 -> 2.8 m/s and 0.022 -> 0.007
respectively over 20 days; temperature stayed tightly bounded at
~285-291K). Same grid/constants/physics as the smoke test, just extended
to the full 1000-day duration and standard 50-day checkpoint cadence used
throughout this project, so a KE/temperature plateau can actually be
assessed (20 days isn't enough to judge convergence one way or the other
for a deep, radiatively-slow atmosphere).

`flux_heat_gp=5.7 W/m^2` (dinosaur's `GiantPlanetGreyRadiation` default,
matching Isca's `surface_flux.F90` module default and the poster's own
stated constant-flux baseline) and `dry_convection` `tau=21600s`/`gamma=1.0`
(dinosaur's `DryConvectiveAdjustment` defaults, matching
`giant_planet_test_case.py`'s `dry_convection_nml`) are both left at their
class defaults -- no override needed, see `jupiter_gcm_utils.
build_model_equations`'s `'grey_radiation'` branch.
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
LAYERS = 60
SCALE_HEIGHTS = 6  # lowered from 11 (2026-09-07): brings the model top down to ~0.03 bar,
# matching Isca's actual top level (~0.034 bar) instead of dinosaur's previous ~2e-4 bar --
# no need to resolve up to 1e-4 bar. Also tightens resolution near 1 bar as a side effect
# (13 levels within a factor of 2 of 1 bar now, vs Isca's 9 -- previously dinosaur had only 7).
P0 = 25e5 * units.pascal  # 25 bar, Stephen's standing instruction
DT = 10 * units.minute
SAVE_EVERY = 10 * units.day
CHECKPOINT_EVERY = 50 * units.day
TOTAL_TIME = 6000 * units.day
# Extended twice now (2026-09-02): 1000 -> 3000 days because KE hadn't
# plateaued (still accelerating growth at day 3000: delta-KE per 500-day
# window rising, not falling); 3000 -> 6000 because Phase 3's comparison
# (grey_radiation_results_log.ipynb section 5) found neither the
# constant nor polar-enhanced case had developed real eddy activity by
# day 3000 -- reaching a genuinely eddying, structured regime is the
# single biggest lever on actually answering the science question, and
# this run is cheap (~34 min/1000 days on GPU). Resumes from the
# existing 3000-day checkpoint, not a restart.

# Lian & Showman's own smaller-planet parameters -- see
# run_grey_radiation_t85_smoketest.py's comments for why a matching custom
# `Scale` is required, not just overridden `from_si()` constants.
REDUCED_RADIUS = 25559e3 * units.m
REDUCED_OMEGA = 1.0124e-4 / units.s
REDUCED_GRAVITY = 7.77 * units.m / units.s**2
REDUCED_SCALE = dinosaur.scales.Scale(
    REDUCED_RADIUS, 1 / (2 * REDUCED_OMEGA), 1 * units.kilogram, 1 * units.degK
)

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'runs',
    'grey_radiation_t85_1000day',
)
EXP_NAME = 'grey_radiation_t85_1000day'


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
      'grey_radiation', coords, physics_specs, ref_temps, orography, P0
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
