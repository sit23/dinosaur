"""Phase 3 / matched-config comparison: latitude-dependent, polar-enhanced
`flux_heat_gp`, at the exact grid and parametrization Stephen's actual
poster-quality Isca 3D runs used
(`small_giant_planet_t85_low_diss_consv_energy_del_flux_-8.0`, traced to
commit e95e2132 on Isca branch moist_giant_23 via
/home/links/sit204/project_specific_codes/jupiter_heat_flux -- see this
session's notes). Directly comparable against `run_grey_radiation_t85_
1000day.py` (`del_flux_0.0`, the constant-flux counterpart at the same grid).

Profile changed (2026-09-07) from an earlier ad-hoc Pirraglia-motivated
shape (`flux0*(1+2*sin(lat)**2)`) to `grey_radiation.legendre_p2_internal_
flux(flux0, delta)`, which matches Isca's own `delta_int_flux` parametrization
in `two_stream_gray_rad_nml` exactly:

  flux(lat) = flux0 + (delta/3) * (1 - 3*sin(lat)**2)

`flux0=5.7 W/m^2` matches the constant-flux baseline's global mean exactly
(the `sin(lat)**2` term is cos(lat)-weighted mean-zero, same
total-energy-preserving property the old profile aimed for by construction
here, not by a separate renormalization step). `delta=-8.0 W/m^2` matches
Isca's actual `del_flux_-8.0` run precisely -- note Isca's sign convention:
`flux(equator) - flux(pole) = delta`, so *negative* delta is polar-enhanced.
At delta=-8.0: flux(equator)=5.7-8/3=~3.03 W/m^2, flux(pole)=5.7+16/3=~11.03
W/m^2, a ~3.6x pole/equator ratio -- close to, not identical to, the old
profile's exact-3x ratio, since this is now grounded in Stephen's actual
sweep parameter rather than a fresh derivation from Pirraglia's figure.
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
TOTAL_TIME = 25000 * units.day  # matches the constant-flux baseline's target duration
# History on the OLD (25 bar/60 level) grid, kept for context: extended from 3000 days
# (2026-09-02), matching run_grey_radiation_t85_1000day.py's extension for the same
# reason (neither case had developed real eddy activity by day 3000; see
# grey_radiation_results_log.ipynb section 5). Set to 25000 (2026-09-08) to match the
# actual equilibration point measured directly from Isca's own poster-run data this
# session (del_flux=-8.0's KE/OLR trajectory settles into fluctuation-dominated
# quasi-equilibrium by day ~20,000-25,000). Starts fresh (renamed output dir, no
# checkpoint to resume from -- the flux profile itself changed too, see module
# docstring). Measured wall-clock on this grid (same physics/grid cost as the
# constant-flux case): ~21.9 min/1000 days steady-state, so ~9.1 hours total.

REDUCED_RADIUS = 25559e3 * units.m
REDUCED_OMEGA = 1.0124e-4 / units.s
REDUCED_GRAVITY = 7.77 * units.m / units.s**2
REDUCED_SCALE = dinosaur.scales.Scale(
    REDUCED_RADIUS, 1 / (2 * REDUCED_OMEGA), 1 * units.kilogram, 1 * units.degK
)

FLUX0 = 5.7 * units.W / units.m**2
DELTA = -8.0 * units.W / units.m**2  # matches Isca's del_flux_-8.0 exactly

polar_enhanced_flux = dinosaur.grey_radiation.legendre_p2_internal_flux(
    FLUX0, DELTA
)

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'runs',
    'grey_radiation_del_flux_-8.0_t85_3bar',
)
EXP_NAME = 'grey_radiation_del_flux_-8.0_t85_3bar'
# Renamed from grey_radiation_polar_t85_3bar_3000day (2026-09-07): the flux
# profile itself changed (see module docstring) in addition to the earlier
# 3 bar/40 level grid change, so this starts fresh either way -- named after
# Isca's own del_flux_-8.0 convention for direct comparability.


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
