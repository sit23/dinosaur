"""Basin-of-attraction test (2026-10-01/02, Stephen's suggestion): warm-start
dinosaur's radiation-only column model from Isca's own converged
equilibrium profile (not the usual isothermal 170K) and run it out to see
whether it drifts back to dinosaur's own usual equilibrium or stays near
Isca's -- directly tests whether the discrete system has a single global
attractor (as Stephen expects physically) or multiple stable equilibria
(which would finally explain the persistent, formula-agreement-despite-
different-equilibria paradox found throughout this investigation).

Same 500,000-day duration as the original equilibration (to give it the
same opportunity to settle), same physics (radiation only, no convection,
no diffusion). Only the initial condition differs.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dinosaur
import jax
import jax.numpy as jnp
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
  lat = jcm.latitudes_from_grid(max_wavenumber=85, gaussian_nodes=64)
  print(f'n_lat = {lat.shape[0]}', flush=True)

  T0_field = jnp.asarray(np.load(os.path.join(
      jcm.ANALYSIS_DATA_DIR, 'isca_FIXED_equilibrium_on_dino_grid.npy')))
  print(f'warm-start (Isca equilibrium) T range: {T0_field.min():.2f} - {T0_field.max():.2f}K', flush=True)

  final_T, diagnostics = jcm.run_column_model(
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
      initial_temperature_field_nd=T0_field,
  )
  final_T.block_until_ready()
  print('basin test (from Isca eq): final_T range', float(final_T.min()), float(final_T.max()), flush=True)

  np.savez(
      os.path.join(jcm.ANALYSIS_DATA_DIR, 'dinosaur_column_radiation_only_BASIN_FROM_ISCA_FIXED_dt43200s_500000days.npz'),
      final_temperature=np.array(final_T),
      temperature_traj=np.array(diagnostics.temperature),
      warm_start=np.array(T0_field),
  )
  print('done.', flush=True)


if __name__ == '__main__':
  main()
