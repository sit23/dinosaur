"""T213 Lian-Showman Jupiter run, 1000 days, using mode-B forcing (alternating
hot/cold latitude bands, dTy*cos^2(8*lat) confined to |lat|<78.75deg, zero
elsewhere, plus delta_theta confined to p<=10 bar) -- see
run_lian_showman_modeB_t85_1000day.py and results_log.ipynb section 9 for
the full derivation and the T85 result this follows up on.

T85 mode B was strikingly successful: multiple alternating zonal jets and a
strong equatorial superrotation (~90-100 m/s) developed by day 1000, unlike
every mode-A run this session (which stayed laminar at T85). This T213 run
checks whether finer resolution changes that picture (more/narrower jets,
a sharper equatorial jet, or a qualitatively different outcome) the way it
did for mode A (T213 developed some late jet-flank eddy activity that T85
never showed).

Same resolution (mw=213/gn=160) and timestep (2 min) as the existing T213
mode-A run, so only the forcing differs.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dinosaur
import jax
import jupiter_gcm_utils as jgu

units = dinosaur.scales.units

MAX_WAVENUMBER = 213
GAUSSIAN_NODES = 160
LAYERS = 60
SCALE_HEIGHTS = 11
P0 = 25e5 * units.pascal
DT = 2 * units.minute
SAVE_EVERY = 50 * units.day
CHECKPOINT_EVERY = 50 * units.day
TOTAL_TIME = 1000 * units.day

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'runs',
    'lian_showman_modeB_t213_1000day',
)
EXP_NAME = 'lian_showman_modeB_t213_1000day'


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
          mode='B',
          dTy=2.6 * units.degK,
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
