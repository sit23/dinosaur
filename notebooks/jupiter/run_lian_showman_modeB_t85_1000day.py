"""T85 Lian-Showman Jupiter run, 1000 days, using mode-B forcing (alternating
hot/cold latitude bands, dTy*cos^2(8*lat) confined to |lat|<78.75deg, zero
elsewhere) instead of the mode-A forcing (smooth dTy*cos^2(lat), unconfined
in pressure) used for every other run this session.

Mode B is the case in Lian & Showman (2008) that produces the equatorial
superrotation and violates the barotropic/Charney-Stern stability criteria
(their Section 3.4/Fig. 4) -- their mode-A case does not. Also uses the
paper's actual delta_theta=0-below-pT confinement (p_forcing_top=10 bar,
their Section 2.1's ~2-10 bar range) and their mode-B amplitude (dTy=2.6K,
vs. mode A's 8K), both via forcing_kwargs -- see held_suarez.py's updated
LianShowmanForcing docstring for the full derivation.

Same grid/dt/filter as the working per-field-filter T85 mode-A reference
run (run_lian_showman_t85_perfield_filter_1000day.py), so the only
intentional difference from that run is the forcing pattern itself. The
paper's own resolution study found 256x128 (this run's exact output grid)
"inadequately resolved the deformation radius... insufficient for resolving
baroclinic instabilities on Jupiter" at their real-Jupiter parameters -- so
this is as much a check of whether that limitation shows up here too as it
is a mode-B test in its own right.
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

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'runs',
    'lian_showman_modeB_t85_1000day',
)
EXP_NAME = 'lian_showman_modeB_t85_1000day'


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
      # SPEEDY defaults (2h/12h/24h at del^2/del^4/del^4), same as the
      # working mode-A T85 reference run.
      resume=True,
  )


if __name__ == '__main__':
  main()
