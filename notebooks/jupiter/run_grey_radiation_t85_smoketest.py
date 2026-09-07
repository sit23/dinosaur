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
LAYERS = 40  # matches Isca's actual poster-run grid (2026-09-07 update -- see below).
SCALE_HEIGHTS = 4.5  # matches Isca's `scale_heights` in the same runs.
P0 = 3e5 * units.pascal  # 3 bar, matching Isca's `reference_sea_level_press` in the
# actual poster-quality 3D runs (small_giant_planet_t85_low_diss_consv_energy_del_flux_*,
# found in /home/links/sit204/project_specific_codes/jupiter_heat_flux and traced to
# commit e95e2132 on Isca branch moist_giant_23 via each run's git_hash_used.txt).
# Grey-radiation runs specifically use this shallower/coarser grid -- unlike the
# Lian-Showman relaxation runs, grey radiation has a depth-varying effective radiative
# timescale, so a deep (e.g. 25 bar) domain makes spinup take much longer; Stephen's own
# poster runs used 3 bar/40 levels for exactly this reason, so grey-radiation driver
# scripts match that here while the Lian-Showman scripts intentionally keep their own
# (25 bar/60 level) configuration.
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
    'grey_radiation_t85_3bar_smoketest',
)
EXP_NAME = 'grey_radiation_t85_3bar_smoketest'
# Renamed from grey_radiation_t85_smoketest (2026-09-07): the grid change (3 bar/40
# levels, see above) makes the old 25 bar/60 level checkpoints shape-incompatible --
# a fresh output dir avoids `resume=True` trying to load them.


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
