"""Same as `run_grey_radiation_t85_1000day.py` (T85, 3 bar, del_flux=0.0,
per_field_diffusion filter, no vertical diffusion), plus Isca's near-surface
Rayleigh drag (`dinosaur.rayleigh_bottom_drag.RayleighBottomDrag`), configured
to match Isca's actual reference exactly: `zero_eq_drag=True` (drag off
within ~32.9 degrees of the equator, on at a 10-day timescale poleward of
that, ramped in below sigma=0.85).

Context (Stephen, 2026-09-25): found that dinosaur's grey-radiation setup has
no drag/sponge term of any kind, while Isca's reference has two (a
latitude-independent top sponge, not ported -- not physically motivated, and
a near-surface Rayleigh drag with this equatorial on/off structure, which
*is* ported here) -- a candidate explanation for dinosaur's winds/KE
consistently running well above Isca's throughout this project. This run is
the direct test: does matching Isca's actual drag setup close the gap?
Verified via a 500-day smoke test (both this and the `zero_eq_drag=False`
sibling) before committing to the full run: no crash, drag visibly and
substantially weakens high-latitude near-surface winds vs. the no-drag
baseline (0.110 -> 0.059 mean |u| at |lat|>40deg, level 0), as physically
expected.

Compare against: (a) the existing no-drag T85 baseline
(`grey_radiation_t85_3bar_1000day`), to isolate drag's effect on dinosaur's
own dynamics; (b) Isca's actual reference (already has zero_eq_drag=True,
no new Isca run needed for this side); (c) the `zero_eq_drag=False` sibling
run, and Isca's own new `zero_eq_drag=False` run, as a matched secondary
comparison.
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
LAYERS = 40
SCALE_HEIGHTS = 4.5
P0 = 3e5 * units.pascal
DT = 10 * units.minute
SAVE_EVERY = 10 * units.day
CHECKPOINT_EVERY = 50 * units.day
TOTAL_TIME = 25000 * units.day  # matches the no-drag baseline's own equilibration point.

# Isca's actual rayleigh_bottom_drag_nml values (run0150/input.nml + Fortran
# defaults for params not in the written namelist -- see
# dinosaur/rayleigh_bottom_drag.py's module docstring).
DRAG_KWARGS = {
    'kf': 1 / (10 * units.day),
    'sigma_b': 0.85,
    'zero_eq_drag': True,
    'rc': 0.84,
    'do_energy_conserv_ray': True,
}

REDUCED_RADIUS = 25559e3 * units.m
REDUCED_OMEGA = 1.0124e-4 / units.s
REDUCED_GRAVITY = 7.77 * units.m / units.s**2
REDUCED_SCALE = dinosaur.scales.Scale(
    REDUCED_RADIUS, 1 / (2 * REDUCED_OMEGA), 1 * units.kilogram, 1 * units.degK
)

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'runs',
    'grey_radiation_t85_drag_zeroeq_3bar_del_flux_0.0',
)
EXP_NAME = 'grey_radiation_t85_drag_zeroeq_3bar_del_flux_0.0'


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
      drag_kwargs=DRAG_KWARGS,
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
