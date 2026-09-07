"""Phase 3 of WEEK_PLAN_2026-08-28.md: the actual science question. Same
grid/reduced-radius-constants/duration as
`run_grey_radiation_t85_1000day.py` (Phase 2's constant-flux baseline,
which this run directly compares against -- run for the same 3000-day
duration, not re-run here), but with a latitude-dependent, polar-enhanced
`flux_heat_gp` instead of the uniform 5.7 W/m^2 default.

Profile shape and normalization grounded directly in Pirraglia (1984)'s
inferred internal-flux curve (`papers/thomson_poster_final.pdf`'s Figure
1, re-read for this phase rather than worked from memory): the "INTERNAL"
curve there shows ~3.5-4 W/m^2 near the equator rising to a
dashed-extrapolated ~10-12 W/m^2 near the poles, and its "UNIFORM
INTERNAL" reference line (~5.4 W/m^2) closely matches the field's
standard constant-flux value (5.7 W/m^2, used in section 2's baseline).
The poster's own text independently states the shallow-water "strong
polar forcing" case uses "polar forcing approximately 3 times the
equatorial strength, mirroring the limiting case shown in figure 1" --
giving a concrete pole/equator ratio to match.

Profile: `flux(lat) = flux0 * (1 + 2*sin(lat)**2)`, so flux(0)=flux0 and
flux(+-90deg)=3*flux0 (matching the ~3x ratio above). `flux0` is chosen
so the area-weighted (cos(lat)-weighted) global-mean flux equals 5.7 W/m^2
exactly, matching Phase 2's baseline -- this isolates the effect of the
flux's *spatial distribution* from its *total* (a total-energy-preserving
comparison, not one where the polar case simply has more energy input
overall). Solving analytically: mean of `(1+2*sin^2(lat))` under
cos(lat)-weighting over the sphere is exactly 5/3, so `flux0 = 5.7*3/5 =
3.42 W/m^2` (verified numerically before use, not just by hand).

Per the poster's own framing, this is offered explicitly "as a limiting
case" (Pirraglia's own analysis conflates atmospheric heat redistribution
with a genuinely spatially-varying interior flux) -- the poster itself
recommends investigating profiles "as peaked as this one or less", so
this specific profile is the most-peaked case worth trying first, not
necessarily the most physically likely one.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dinosaur
import jax
import numpy as np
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
TOTAL_TIME = 6000 * units.day  # matches the constant-flux baseline's extended duration
# History on the OLD (25 bar/60 level) grid, kept for context: extended from 3000 days
# (2026-09-02), matching run_grey_radiation_t85_1000day.py's extension for the same
# reason (neither case had developed real eddy activity by day 3000; see
# grey_radiation_results_log.ipynb section 5). Isca's own poster runs at this grid (3
# bar/40 levels) needed ~27,000 days before a real equatorial jet formed -- 6000 days
# is likely still not enough on the new grid either; this now starts fresh (renamed
# output dir below, no checkpoint to resume from) rather than resuming the old grid's
# run, so TOTAL_TIME may need extending again once this is actually relaunched.

REDUCED_RADIUS = 25559e3 * units.m
REDUCED_OMEGA = 1.0124e-4 / units.s
REDUCED_GRAVITY = 7.77 * units.m / units.s**2
REDUCED_SCALE = dinosaur.scales.Scale(
    REDUCED_RADIUS, 1 / (2 * REDUCED_OMEGA), 1 * units.kilogram, 1 * units.degK
)

FLUX0 = 5.7 * 3 / 5 * units.W / units.m**2  # 3.42 W/m^2, see module docstring


def polar_enhanced_flux(lat):
  return FLUX0 * (1 + 2 * np.sin(lat) ** 2)


OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'runs',
    'grey_radiation_polar_t85_3bar_3000day',
)
EXP_NAME = 'grey_radiation_polar_t85_3bar_3000day'
# Renamed from grey_radiation_polar_t85_3000day (2026-09-07): the grid change (3 bar/40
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
      'grey_radiation', coords, physics_specs, ref_temps, orography, P0,
      forcing_kwargs=dict(flux_heat_gp=polar_enhanced_flux),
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
