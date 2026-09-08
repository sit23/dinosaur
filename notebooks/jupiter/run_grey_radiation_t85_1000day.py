"""Full 1000-day grey-radiation + dry-convection Jupiter GCM run at T85,
reduced-radius ("small Jupiter") parameters -- Phase 2 of
WEEK_PLAN_2026-08-28.md.

Grid updated (2026-09-07) to 3 bar/40 levels/scale_heights=4.5, matching
Isca's actual poster-quality 3D runs exactly (see the P0/LAYERS/SCALE_HEIGHTS
comments below) -- previously this ran at 25 bar/60 levels, which was never
what Stephen's own runs used. `run_grey_radiation_t85_smoketest.py`'s
20-day smoke test should be re-run against this new grid before trusting
this longer run; its previously-recorded numbers (from the old 25 bar/60
level grid) no longer apply.

`flux_heat_gp=5.7 W/m^2` with `internal_flux_method='upward_lw_bc'` and
`integration_method='pade'` (dinosaur's `GiantPlanetGreyRadiation` defaults,
matching Isca's `int_flux_gp_lw`/`do_normal_integration_method=False` in
`two_stream_gray_rad.F90` -- confirmed directly from the poster runs'
`input.nml`, not just the column-model sweeps that validated them) and
`dry_convection` `tau=21600s`/`gamma=1.0` (dinosaur's `DryConvectiveAdjustment`
defaults, matching `giant_planet_test_case.py`'s `dry_convection_nml`) are
all left at their class defaults -- no override needed, see `jupiter_gcm_utils.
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
SAVE_EVERY = 10 * units.day
CHECKPOINT_EVERY = 50 * units.day
TOTAL_TIME = 25000 * units.day
# History on the OLD (25 bar/60 level) grid, kept for context: extended
# twice (2026-09-02), 1000 -> 3000 days because KE hadn't plateaued, then
# 3000 -> 6000 because neither the constant- nor polar-enhanced case had
# developed real eddy activity by day 3000 (grey_radiation_results_log.ipynb
# section 5). Set to 25000 (2026-09-08) to match the actual equilibration
# point measured directly from Isca's own poster-run data this session
# (del_flux=0.0's KE/OLR trajectory settles into fluctuation-dominated
# quasi-equilibrium by day ~20,000-25,000, not the ~27,000 guessed
# previously). Measured wall-clock on this grid: ~21.9 min/1000 days
# steady-state, so ~9.1 hours total. Resumes from the wall-clock-benchmark
# checkpoint (day 200) rather than restarting.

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
    'grey_radiation_t85_3bar_1000day',
)
EXP_NAME = 'grey_radiation_t85_3bar_1000day'
# Renamed from grey_radiation_t85_1000day (2026-09-07): the grid change (3 bar/40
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
