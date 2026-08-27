"""T85 Lian-Showman Jupiter run: 1000 days, uniform del^8 hyperdiffusion at a
2.4-hour truncation-wavenumber e-folding time for divergence, vorticity, and
temperature alike -- matching Isca's spectral-core default damping
(`spectral_dynamics_nml`'s `damping_coeff`=1.15740741e-4/s ~= 1/(2.4h),
`damping_order`=4 as configured for the Isca Lian-Showman comparison run,
applied uniformly since no per-field override is set there either).

This directly tests the hyperdiffusion-order comparison worked out
alongside the Isca run: the reference per-field filter's divergence term
(SPEEDY's del^2/2h) is far less scale-selective than either SpeedyWeather's
or Isca's del^8 schemes, and reaches a 1.5-day e-folding time at l=20 --
right in the range that matters for baroclinic eddies -- while del^8
schemes leave that scale essentially undamped for centuries. If that's
really why T85's eddy KE is ~0% of total (vs. SpeedyWeather's ~19%), this
run (order raised from del^2/del^4 to del^8 across the board, same 2.4h
truncation tau for all three fields) should show meaningfully more eddy
activity than the per-field reference -- but it also removes the aggressive
low-order divergence damping that originally fixed the T85 pole
instability, so it's a real test of whether that fix still holds, not just
a strength tweak.

Same dt (5 min), resolution (T85/60 levels), and output/checkpoint cadence
as the per-field reference run, for a like-for-like comparison. Safe to
kill and re-launch identically -- resumes from the last checkpoint.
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
LAYERS = 60
SCALE_HEIGHTS = 11
P0 = 25e5 * units.pascal
DT = 5 * units.minute
SAVE_EVERY = 10 * units.day
CHECKPOINT_EVERY = 10 * units.day
TOTAL_TIME = 1000 * units.day

ISCA_LIKE_TAU = 2.4 * units.hour  # 1/1.15740741e-4 s, Isca's damping_coeff default
ISCA_LIKE_ORDER = 4  # del^8, matching damping_order=4 as used in the Isca comparison run

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'runs',
    'lian_showman_t85_iscalike_filter_1000day',
)
EXP_NAME = 'lian_showman_t85_iscalike_filter_1000day'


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
  physics_specs = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si()

  state, ref_temps, orography = jgu.initial_state(coords, physics_specs, p0=P0)
  equations = jgu.build_model_equations(
      'lian_showman', coords, physics_specs, ref_temps, orography, P0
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
      div_tau=ISCA_LIKE_TAU, div_order=ISCA_LIKE_ORDER,
      vor_tau=ISCA_LIKE_TAU, vor_order=ISCA_LIKE_ORDER,
      temp_tau=ISCA_LIKE_TAU, temp_order=ISCA_LIKE_ORDER,
      resume=True,
  )


if __name__ == '__main__':
  main()
