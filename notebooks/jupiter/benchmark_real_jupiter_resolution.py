"""Stage-0 cost benchmark for the heat-flux paper: ms per time step and peak
GPU memory of the paper configuration at real Jupiter parameters, as a
function of horizontal resolution.

Configuration: the one validated against Isca at T85 (grey radiation + dry
convection + near-surface drag, zero_eq_drag=True; 40 levels on Isca's
uneven_sigma grid, 3 bar; per-field diffusion filter), but with dinosaur's
default (real) Jupiter radius, rotation and gravity instead of the reduced
"small Jupiter". The time step does not change the cost per step; the step
used for the cost estimate comes from a separate stability check.

Each resolution runs in its own process (memory released between
resolutions). Usage:
    python benchmark_real_jupiter_resolution.py MAX_WAVENUMBER GAUSSIAN_NODES
Prints one CSV line: T, nodes, ms_per_step, peak_GB, compile_s, error
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dinosaur
import jax
import numpy as np
import jupiter_gcm_utils as jgu

units = dinosaur.scales.units
T_MAX, NODES = int(sys.argv[1]), int(sys.argv[2])
STEPS = 20
DT = 5 * units.minute
P0 = 3e5 * units.pascal
DRAG_KWARGS = {'kf': 1 / (10 * units.day), 'sigma_b': 0.85, 'zero_eq_drag': True,
               'rc': 0.84, 'do_energy_conserv_ray': True}


def isca_matched_boundaries(n, h):
  b = np.zeros(n + 1); b[n] = 1.0
  for i in range(1, n):
    b[i] = np.exp(-h * (n - i) / n)
  return b


def main():
  t0 = time.time()
  err, ms, peak = '', float('nan'), float('nan')
  try:
    coords = dinosaur.coordinate_systems.CoordinateSystem(
        horizontal=dinosaur.spherical_harmonic.Grid.construct(
            max_wavenumber=T_MAX, gaussian_nodes=NODES),
        vertical=dinosaur.sigma_coordinates.SigmaCoordinates(isca_matched_boundaries(40, 4.5)),
    )
    physics_specs = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si()
    state, ref_temps, orography = jgu.initial_state(coords, physics_specs, p0=P0)
    equations = dinosaur.time_integration.compose_equations(jgu.build_model_equations(
        'grey_radiation', coords, physics_specs, ref_temps, orography, P0,
        drag_kwargs=DRAG_KWARGS))
    dt = physics_specs.nondimensionalize(DT)
    step_fn = dinosaur.time_integration.imex_rk_sil3(equations, dt)
    filters = [jgu.conserve_global_mean_ps_step_filter()] + [
        jgu.per_field_horizontal_diffusion_step_filter(
            coords.horizontal, dt, tau=physics_specs.nondimensionalize(tau), order=order,
            field_name=name)
        for name, tau, order in [('divergence', 2 * units.hour, 1),
                                 ('vorticity', 12 * units.hour, 2),
                                 ('temperature_variation', 24 * units.hour, 2)]]
    step_fn = dinosaur.time_integration.step_with_filters(step_fn, filters)
    advance = jax.jit(dinosaur.time_integration.trajectory_from_step(
        step_fn, outer_steps=1, inner_steps=STEPS))
    jax.block_until_ready(advance(state))
    compile_s = time.time() - t0
    s = time.time()
    jax.block_until_ready(advance(state))
    ms = (time.time() - s) / STEPS * 1000
    stats = jax.devices()[0].memory_stats() or {}
    peak = stats.get('peak_bytes_in_use', float('nan')) / 1e9
  except Exception as e:  # report OOM etc. rather than crash the sweep
    err = f'{type(e).__name__}: {str(e)[:150]}'.replace(',', ';')
    compile_s = time.time() - t0
  print(f'RESULT,{T_MAX},{NODES},{ms:.2f},{peak:.2f},{compile_s:.0f},{err}', flush=True)


if __name__ == '__main__':
  main()
