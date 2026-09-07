"""T170 Lian-Showman Jupiter run, 1000 days, mode A (smooth cos^2(lat)
forcing, dTy=8K) -- matching Lian & Showman (2008)'s stated production
resolution (512x256, their Section 2.1) exactly, unlike the T85/T213 runs
used earlier in this investigation (256x128 and 640x320 respectively --
see results_log.ipynb section 9 for why T213, despite being *finer* than
the paper's own grid, wasn't a literal match).

Unlike every earlier mode-A run this session, this one uses
`p_forcing_top=10 bar` -- the paper's own delta_theta=0-below-pT
confinement (Eq. 6), which mode-A runs never had before mode B introduced
it. This makes mode A and mode B differ *only* in forcing pattern, closing
the causality gap flagged in section 9 (mode B's T85 success could
previously have been due to the pattern, the confinement fix, or both).

Bottom pressure stays at 25 bar (this session's established convention),
not the paper's much deeper (~100+ bar) implied domain -- by design, not
an oversight (Stephen: "I wouldn't go to 300 bar depth or anything like
that").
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
LAYERS = 60
SCALE_HEIGHTS = 6  # lowered from 11 (2026-09-07): brings the model top down to ~0.03 bar,
# matching Isca's actual top level (~0.034 bar) instead of dinosaur's previous ~2e-4 bar --
# no need to resolve up to 1e-4 bar. Also tightens resolution near 1 bar as a side effect
# (13 levels within a factor of 2 of 1 bar now, vs Isca's 9 -- previously dinosaur had only 7).
P0 = 25e5 * units.pascal
DT = 2.5 * units.minute
SAVE_EVERY = 50 * units.day
CHECKPOINT_EVERY = 50 * units.day
TOTAL_TIME = 1000 * units.day

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'runs',
    'lian_showman_modeA_t170_lowtop_1000day',
)
EXP_NAME = 'lian_showman_modeA_t170_lowtop_1000day'
# Renamed from lian_showman_modeA_t170_1000day (2026-09-07): SCALE_HEIGHTS
# changed 11 -> 6 below without a layer-count change, so the old checkpoint
# would otherwise look "compatible" under run_integration_chunked's resume
# check as it stood before this session's fix (which now catches this via
# the vertical_boundaries fingerprint) -- renaming avoids relying on that
# fix alone and keeps the old (SCALE_HEIGHTS=11) run's output on disk intact
# for comparison.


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
      'lian_showman', coords, physics_specs, ref_temps, orography, P0,
      forcing_kwargs=dict(
          mode='A',
          dTy=8.0 * units.degK,
          p_forcing_top=10e5 * units.pascal,
      ),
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
