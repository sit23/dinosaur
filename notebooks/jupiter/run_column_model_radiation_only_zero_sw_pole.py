"""Stephen's suggestion (2026-09-30): test the radiation-only column model
against the classical Milne/Eddington grey radiative-equilibrium solution
T^4(tau) = (3/4)*Teff^4*(tau+2/3), which holds exactly for a pure-LW
(no SW), non-scattering, constant-net-flux slab under the same two-stream
closure both codebases use.

A first pass reused the near-pole grid point (lat~88.93deg) from the
existing full-latitude radiation-only run, but insolation there isn't
*exactly* zero (cos(88.93deg)~0.0187, ~0.3 W/m^2 out of solar_constant=
50.7 -- ~5% of the 5.7 W/m^2 internal flux, not negligible). This script
runs a single column at the exact mathematical pole (lat=pi/2, cos(lat)~
6e-17 in float64 -- genuinely zero to machine precision) instead, for a
clean test with no SW-contamination ambiguity.

Same small-Jupiter reduced-radius parameters, 3bar/40-level/
scale_heights=4.5 grid, and 500,000-day duration as the full-latitude
radiation-only run, for direct comparability -- single column, not the
full latitude array, since with lat=pi/2 exactly there's nothing latitude
-dependent left to resolve.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dinosaur
import jax
import numpy as np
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


def main():
  print(f'jax devices: {jax.devices()}', flush=True)

  physics_specs = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
      radius_si=REDUCED_RADIUS,
      angular_velocity_si=REDUCED_OMEGA,
      gravity_acceleration_si=REDUCED_GRAVITY,
      scale=REDUCED_SCALE,
  )
  lat = np.array([np.pi / 2])
  print(f'lat = {lat}, cos(lat) = {np.cos(lat)}', flush=True)

  final_T, _ = jcm.run_or_load_column_model(
      'dinosaur_column_radiation_only_ZEROSW_POLE_dt43200s_500000days',
      physics_specs=physics_specs,
      lat=lat,
      layers=40,
      scale_heights=4.5,
      p0=3e5 * units.pascal,
      flux_heat_gp=5.7 * units.W / units.m**2,
      delta_int_flux=0.0 * units.W / units.m**2,
      dt_si=DT_SI,
      total_time_si=TOTAL_DAYS * units.day,
      save_every_si=SAVE_EVERY_DAYS * units.day,
      include_vertical_diffusion=False,
      include_convection=False,
  )
  print('zero-SW pole: final_T range', float(final_T.min()), float(final_T.max()), flush=True)
  print('done.', flush=True)


if __name__ == '__main__':
  main()
