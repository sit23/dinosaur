"""Same grey-radiation + dry-convection Jupiter GCM setup as
`run_grey_radiation_t85_1000day.py` (3 bar/40 levels/scale_heights=4.5,
reduced-radius "small Jupiter" parameters, del_flux=0.0), but at T170
instead of T85.

Context (Stephen, 2026-09-15): is dinosaur's grey-radiation comparison to
Isca possibly resolution-limited at T85? Keeps `filter_type=
'per_field_diffusion'` (the SPEEDY-style smooth filter used everywhere in
this project except the dedicated exponential-cutoff experiments in
`run_grey_radiation_expcutoff*.py`) rather than switching filter families --
Stephen's own read of those experiments was that the smooth filter is
noticeably more stable, and this run is specifically testing resolution as
its own, single variable, not re-opening the filter-family question.

Horizontal grid doubled from T85's own values (`MAX_WAVENUMBER` 85->170,
`GAUSSIAN_NODES` 64->128), matching this project's existing T170 convention
exactly (see `run_lian_showman_modeA_t170_1000day.py` -- same 128/170 ratio
as T85's 64/85). `DT` reduced 10min->2.5min to match that same T170
precedent (CFL is set by horizontal grid spacing, not the vertical grid, so
this follows even though grey-radiation's vertical grid, unlike
Lian-Showman's, is unchanged here).

Vertical grid (`LAYERS`/`SCALE_HEIGHTS`/`P0`) deliberately left identical to
the T85 grey-radiation baseline -- this run isolates horizontal resolution
as the one variable under test, not vertical.

`TOTAL_TIME=25000` days matches the T85 baseline's own measured
equilibration point (from Isca's actual poster-run data). Given T170's
substantially higher cost, launched with a plan to report a real
measured-wall-clock estimate for the full run back to Stephen after the
first couple of chunks, before assuming the full 25,000 days is worth
committing to as-is.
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
LAYERS = 40  # unchanged from the T85 grey-radiation baseline -- see module docstring.
SCALE_HEIGHTS = 4.5  # unchanged from the T85 grey-radiation baseline.
P0 = 3e5 * units.pascal  # 3 bar, unchanged from the T85 grey-radiation baseline.
DT = 2.5 * units.minute  # matches this project's existing T170 precedent (CFL-driven).
SAVE_EVERY = 10 * units.day
CHECKPOINT_EVERY = 50 * units.day
TOTAL_TIME = 25000 * units.day  # matches the T85 baseline's own equilibration point.

REDUCED_RADIUS = 25559e3 * units.m
REDUCED_OMEGA = 1.0124e-4 / units.s
REDUCED_GRAVITY = 7.77 * units.m / units.s**2
REDUCED_SCALE = dinosaur.scales.Scale(
    REDUCED_RADIUS, 1 / (2 * REDUCED_OMEGA), 1 * units.kilogram, 1 * units.degK
)

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'runs',
    'grey_radiation_t170_3bar_del_flux_0.0',
)
EXP_NAME = 'grey_radiation_t170_3bar_del_flux_0.0'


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
