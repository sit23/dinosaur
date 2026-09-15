"""Full 3D grey-radiation + dry-convection + **vertical-diffusion** Jupiter
GCM run at T85, reduced-radius ("small Jupiter") parameters, `delta_int_
flux=0.0` -- otherwise identical to `run_grey_radiation_t85_1000day.py`
(same grid, same physics defaults, same 25,000-day target), except this one
adds `vertical_diffusion.make_step_filter` via `run_integration_chunked`'s
new `extra_filters` argument.

Context (Stephen, 2026-09-11, before heading away for the weekend): the
Lian-Showman comparison found the dycore matches Isca well; the column
-model comparison (`column_model_results_log.ipynb`) found the physics
(radiation + convection + the newly-fixed vertical diffusion) matches
Isca's own column model well too. If both of those hold up, the full 3D
grey-radiation run -- which has so far been missing vertical diffusion
entirely -- is the natural next thing to fix and re-compare against Isca's
existing matched `del_flux=0.0` reference
(`small_giant_planet_t85_low_diss_consv_energy_del_flux_0.0` in
`isca_data_intel`, traced to commit `e95e2132` on `moist_giant_23`).

Unlike the column model (`u=v=0` throughout, matching Isca's own
column-model convention), this uses the dycore's *real* wind shear for the
Richardson number in `young_read_diffusivity`.

**Known incompleteness, found while setting up the resolution_dependent
-damping comparison run alongside this one**: this only diffuses
temperature, not momentum. That matches Isca's `shallow_sweep_small_
planet_dynamics_lower_diss.py` (`rich_prandtl=0.0`, `delta_int_flux=-8.0`
only) -- but the script that actually produced *this* run's real
comparison target, `small_giant_planet_t85_low_diss_consv_energy_del_
flux_0.0` (`shallow_sweep_small_planet_dynamics_2.py`), uses
`rich_prandtl=1.0` instead, i.e. it *does* diffuse momentum (`K_m=K_t`).
`vertical_diffusion.make_step_filter` doesn't do that yet (would need to
vertically diffuse nodal u/v and convert back to a vorticity/divergence
tendency -- not yet implemented). So this run is a genuine but
*incomplete* test of the diffusion hypothesis (temperature-mixing only);
report it as that, not as a full replication of the reference physics.

Run: python3 run_grey_radiation_with_diffusion_t85_del_flux_0.0.py (dino
env). Expect somewhat more than the no-diffusion case's ~9.1h for 25,000
days, given the extra per-step implicit tridiagonal solve -- not yet
benchmarked.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dinosaur
import jax
import jupiter_gcm_utils as jgu
from dinosaur import vertical_diffusion

units = dinosaur.scales.units

MAX_WAVENUMBER = 85
GAUSSIAN_NODES = 64
LAYERS = 40
SCALE_HEIGHTS = 4.5
P0 = 3e5 * units.pascal
DT = 10 * units.minute
SAVE_EVERY = 10 * units.day
CHECKPOINT_EVERY = 50 * units.day
TOTAL_TIME = 25000 * units.day  # matches the no-diffusion case's own equilibration point.

REDUCED_RADIUS = 25559e3 * units.m
REDUCED_OMEGA = 1.0124e-4 / units.s
REDUCED_GRAVITY = 7.77 * units.m / units.s**2
REDUCED_SCALE = dinosaur.scales.Scale(
    REDUCED_RADIUS, 1 / (2 * REDUCED_OMEGA), 1 * units.kilogram, 1 * units.degK
)

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'runs',
    'grey_radiation_with_diffusion_t85_3bar_del_flux_0.0',
)
EXP_NAME = 'grey_radiation_with_diffusion_t85_3bar_del_flux_0.0'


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

  diffusion_filter = vertical_diffusion.make_step_filter(
      coords, physics_specs, ref_temps, dt_si=DT,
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
      extra_filters=[diffusion_filter],
      resume=True,
  )


if __name__ == '__main__':
  main()
