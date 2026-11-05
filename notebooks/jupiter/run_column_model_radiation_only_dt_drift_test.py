"""Timestep-sensitivity check for the pure-radiation-only column config
specifically (2026-09-30) -- the project's earlier dt=43200s validation
(`build_column_model_results_log.py`'s dt-sweep section) used the *default*
`run_column_model` call, i.e. WITH convection and diffusion both on
(neither `include_convection=False` nor `include_vertical_diffusion=False`
was passed there) -- so dt=43200s has never actually been validated for
the radiation-only case, which has no convective relaxation to provide
numerical damping. The stability argument used to justify dt=43200s
(`dt < 2*dry_convection_tau`) is explicitly tied to the convection
timescale and doesn't obviously apply once convection is removed.

Rather than a fresh 500,000-day equilibration at a much smaller dt (would
take ~72x longer, up to a day of wall-clock), warm-starts from the
already-converged dt=43200s profile (`dinosaur_column_radiation_only_
dt43200s_500000days.npz`) and continues for a further 20,000 days at
dt=600s (the project's other well-validated reference timestep). If
dt=43200s converged to a genuinely different (wrong) equilibrium than
dt=600s would, the profile should visibly drift during this continuation;
if dt=43200s is fine, the profile should stay essentially where it was
(a real equilibrium is a fixed point regardless of which stable dt you
use to evaluate it).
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

DT_SI = 600 * units.s  # much finer than the 43200s the equilibrium was found at
CONTINUE_DAYS = 20_000
SAVE_EVERY_DAYS = 70  # keeps steps/chunk ~10,000, matching the proven dt=43200s runs
                      # (save_every_days=5000 there); a much larger chunk length
                      # (e.g. the original 1000-day attempt, 144,000 steps/chunk)
                      # triggered CUDA OOM at 20+GiB scan-compilation buffers.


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

  d = np.load(os.path.join(jcm.ANALYSIS_DATA_DIR, 'dinosaur_column_radiation_only_dt43200s_500000days.npz'))
  T0_field = d['final_temperature']  # already nondimensional == Kelvin (temp scale = 1 degK)
  print(f'warm-start T range: {T0_field.min():.2f} - {T0_field.max():.2f}K', flush=True)

  final_T, diagnostics = jcm.run_column_model(
      physics_specs=physics_specs,
      lat=lat,
      layers=40,
      scale_heights=4.5,
      p0=3e5 * units.pascal,
      flux_heat_gp=5.7 * units.W / units.m**2,
      delta_int_flux=0.0 * units.W / units.m**2,
      dt_si=DT_SI,
      total_time_si=CONTINUE_DAYS * units.day,
      save_every_si=SAVE_EVERY_DAYS * units.day,
      include_vertical_diffusion=False,
      include_convection=False,
      initial_temperature_field_nd=T0_field,
  )
  final_T.block_until_ready()

  print('after 20,000 more days at dt=600s: final_T range', float(final_T.min()), float(final_T.max()), flush=True)
  diff = np.array(final_T) - T0_field
  print(f'drift from dt=43200s equilibrium: RMS={np.sqrt(np.mean(diff**2)):.4f}K, max={np.max(np.abs(diff)):.4f}K', flush=True)

  np.savez(
      os.path.join(jcm.ANALYSIS_DATA_DIR, 'dinosaur_column_radiation_only_dt_drift_test.npz'),
      final_temperature=np.array(final_T),
      temperature_traj=np.array(diagnostics.temperature),
      warm_start=T0_field,
  )
  print('done.', flush=True)


if __name__ == '__main__':
  main()
