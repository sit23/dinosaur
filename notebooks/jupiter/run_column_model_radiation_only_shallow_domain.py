"""Shallow-domain test (2026-10-02, Stephen's suggestion): rerun the
pure-radiation-only column comparison with the domain truncated at 1 bar
instead of 3 bar, to check whether integrating through the deep,
optically-thick lower layers is what drives the two codebases' diverging
equilibria.

Important subtlety handled here: both codebases hardcode the LW/SW
optical-depth formulas' reference pressure at 3e5 Pa, *independent* of
the column's own surface pressure (confirmed by reading Isca's Fortran:
`lw_tau(k) = lw_tau_0_gp*(p_half(k)/3.e5)**lw_tau_exponent_gp`, literally
`/3.e5`, not `/reference_sea_level_press`). So this script sets `p0=1e5
Pa` (the new, shallower domain -- sigma=1 now maps to 1 bar) but passes
`tau_reference_pressure=3e5*units.pascal` explicitly (new
`run_column_model` parameter, added for this test) to keep the optical
-depth-vs-pressure relationship exactly as it was in the full 3-bar
version -- this is genuinely "truncate the same atmosphere at 1 bar
instead of integrating down to 3 bar", not "rescale to a new, shallower
atmosphere with its own different reference pressure" (which would
confound the test with an unrelated opacity change). `internal_flux` is
kept at the same 5.7 W/m^2 -- physically, the energy flux from the deep
interior passing through this now-shallower "bottom" boundary is the
same conserved flux regardless of where the domain happens to be cut off
(no SW absorption or convection between the true 3-bar depth and this
new 1-bar cutoff to change that in this radiation-only configuration).

Compare against `column_radiation_only_shallow_domain_small_planet.py`
on the Isca side (`reference_sea_level_press=1.0e5` -- no code change
needed there, confirmed the tau reference is hardcoded regardless).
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

DT_SI = 43200 * units.s
TOTAL_DAYS = 500_000
SAVE_EVERY_DAYS = 5_000

NEW_P0 = 1e5 * units.pascal  # 1 bar, vs. the usual 3 bar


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
      'dinosaur_column_radiation_only_SHALLOW_1BAR_dt43200s_500000days',
      physics_specs=physics_specs,
      lat=lat,
      layers=40,
      scale_heights=4.5,
      p0=NEW_P0,
      tau_reference_pressure=3e5 * units.pascal,
      flux_heat_gp=5.7 * units.W / units.m**2,
      delta_int_flux=0.0 * units.W / units.m**2,
      dt_si=DT_SI,
      total_time_si=TOTAL_DAYS * units.day,
      save_every_si=SAVE_EVERY_DAYS * units.day,
      include_vertical_diffusion=False,
      include_convection=False,
  )
  print('shallow domain (1 bar): final_T range', float(final_T.min()), float(final_T.max()), flush=True)
  print('done.', flush=True)


if __name__ == '__main__':
  main()
