"""Short (20-day) smoke test: grey-radiation + dry-convection Jupiter GCM at
T85, reduced-radius ("small Jupiter") parameters -- Phase 2 of
WEEK_PLAN_2026-08-28.md.

The coupled 3D model (PrimitiveEquations + GiantPlanetGreyRadiation +
DryConvectiveAdjustment) has only been validated so far as a short (2-day)
T42 run at *real* Jupiter parameters (grey_radiation_jupiter_demo.ipynb).
This is genuinely new territory: T85 resolution, and -- more importantly --
the reduced-radius/rotation/gravity trick (Lian & Showman's own smaller-
planet values, `a=25559km, Omega=1.0124e-4/s, g=7.77m/s^2`, needed to make
T85 adequate instead of Isca's expensive real-Jupiter T213/1024x320
`giant_planet_test_case.py`) has never been used with this radiation+
convection physics before, only with the Lian-Showman relaxation forcing
in the T85/T213/T170 runs earlier this session (which all actually used
*real* Jupiter parameters, not reduced ones -- to match the paper).

Deliberately short (20 days) and cheap: the point is to check for the kind
of fast, smooth cold-start blow-up documented as a known risk in
WEEK_PLAN_2026-08-28.md's Phase 2 "Known risk" section (Isca's real-Jupiter
`giant_planet` test case shows this; untested whether the reduced-radius
combination has an analogous issue on the dinosaur side) before committing
to a full 1000-day run.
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
SAVE_EVERY = 1 * units.day
CHECKPOINT_EVERY = 1 * units.day
TOTAL_TIME = 20 * units.day

# Lian & Showman's own smaller-planet parameters (already used and validated
# for the Held-Suarez/Lian-Showman forcing this session; genuinely new for
# this radiation+convection setup).
REDUCED_RADIUS = 25559e3 * units.m
REDUCED_OMEGA = 1.0124e-4 / units.s
REDUCED_GRAVITY = 7.77 * units.m / units.s**2

# `scales.DEFAULT_SCALE` nondimensionalizes lengths/times using *real*
# Jupiter's RADIUS/OMEGA -- passing a different `radius_si` to `from_si()`
# alone leaves `coords.horizontal.radius` (always 1.0 by construction) out
# of sync with `physics_specs.radius` (which would come out as
# REDUCED_RADIUS/RADIUS =/= 1.0), raising `PrimitiveEquations`'
# consistency check. A custom scale built from the *same* reduced
# radius/omega keeps the nondimensional radius at exactly 1.0, matching the
# grid. Mass/temperature scale left the same as `DEFAULT_SCALE`
# (1 kg, 1 degK) -- only length/time change for this trick.
REDUCED_SCALE = dinosaur.scales.Scale(
    REDUCED_RADIUS, 1 / (2 * REDUCED_OMEGA), 1 * units.kilogram, 1 * units.degK
)

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'runs',
    'grey_radiation_t85_smoketest',
)
EXP_NAME = 'grey_radiation_t85_smoketest'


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
