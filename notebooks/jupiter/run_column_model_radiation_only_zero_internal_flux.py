"""Stephen's suggestion (2026-09-30): with the pure-radiation-only column
comparison showing a large, opposite-signed bias between codebases (RMS
18.7K/max 44.7K -- see `run_column_model_radiation_only_del_flux_0.0.py`),
and the Milne/Eddington analytic test showing each codebase's *own*
equilibrium deviates from the continuous solution in its own direction (not
a path-dependence effect -- each discrete system settles at its own,
different discrete equilibrium), the next diagnostic is to eliminate one
physical ingredient at a time and see which one the bias tracks.

This script: **F_internal=0** (`flux_heat_gp=0.0`, no `delta_int_flux`
term either), SW insolation left on as normal. Isolates whether the
internal-heat-flux boundary condition specifically (`b_surf_gp = ... +
int_flux_gp_lw + ...` on Isca's side, `internal_flux` in dinosaur's
`longwave_fluxes`) is where the two codebases' two-stream implementations
diverge, since the earlier deep-dive flagged this boundary condition as
the most-localized not-yet-fully-traced candidate (the bias grows
monotonically with optical depth/proximity to that boundary).

Same small-Jupiter reduced-radius parameters and 3 bar/40-level/
scale_heights=4.5 vertical grid as every other run in this investigation.
Compare against `column_radiation_only_zero_internal_flux_small_planet.py`
on the Isca side.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dinosaur
import jax
import jupiter_column_model as jcm

units = dinosaur.scales.units

REDUCED_RADIUS = 25559e3 * units.m
REDUCED_OMEGA = 1.0124e-4 / units.s
REDUCED_GRAVITY = 7.77 * units.m / units.s**2
REDUCED_SCALE = dinosaur.scales.Scale(
    REDUCED_RADIUS, 1 / (2 * REDUCED_OMEGA), 1 * units.kilogram, 1 * units.degK
)

DT_SI = 43200 * units.s  # validated column-model timestep, see column_model_results_log.
TOTAL_DAYS = 500_000
SAVE_EVERY_DAYS = 5_000


def main():
  print(f'jax devices: {jax.devices()}', flush=True)

  physics_specs = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
      radius_si=REDUCED_RADIUS,
      angular_velocity_si=REDUCED_OMEGA,
      gravity_acceleration_si=REDUCED_GRAVITY,
      scale=REDUCED_SCALE,
  )
  lat = jcm.latitudes_from_grid(max_wavenumber=85, gaussian_nodes=64)
  print(f'n_lat = {lat.shape[0]}', flush=True)

  final_T, _ = jcm.run_or_load_column_model(
      'dinosaur_column_radiation_only_ZERO_INTERNAL_FLUX_dt43200s_500000days',
      physics_specs=physics_specs,
      lat=lat,
      layers=40,
      scale_heights=4.5,
      p0=3e5 * units.pascal,
      flux_heat_gp=0.0 * units.W / units.m**2,
      delta_int_flux=0.0 * units.W / units.m**2,
      dt_si=DT_SI,
      total_time_si=TOTAL_DAYS * units.day,
      save_every_si=SAVE_EVERY_DAYS * units.day,
      include_vertical_diffusion=False,
      include_convection=False,
  )
  print('radiation-only, zero internal flux: final_T range', float(final_T.min()), float(final_T.max()), flush=True)
  print('done.', flush=True)


if __name__ == '__main__':
  main()
