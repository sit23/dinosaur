"""Portable dinosaur cost benchmark (Earth Held-Suarez), e.g. for JASMIN.

Measures ms per time step and peak device memory for an Earth Held-Suarez
dry dycore (40 equidistant sigma levels, IMEX RK3) as a function of spectral
resolution and number of GPUs. It uses only upstream dinosaur modules (no
Jupiter code), so it runs anywhere with `pip install dinosaur jax[cuda12]`.
Cost per step depends on the grid and the step count, not on the planet,
so ms/step here transfers to the Jupiter configuration up to the extra
physics (grey radiation, convection, drag). On our A40 that physics is
roughly 10-30 % of the step.

Usage:
    python bench_portable_earth.py                 # default sweep, all devices
    python bench_portable_earth.py --res 85 170 --ndev 1 2
    python bench_portable_earth.py --one 170 2     # one case (used internally)

Every (resolution, ndev) case runs in its own process, so memory is released
between cases and an out-of-memory error doesn't stop the sweep. Output is one
CSV line per case on stdout (also appended to --out):
    T,ndev,mesh,impl,ms_per_step,peak_GB_dev0,compile_s,device,error

Multi-device runs shard the horizontal (x, y) mesh axes via dinosaur's
`spmd_mesh` support, which needs FastSphericalHarmonics. The single-device
runs use the same implementation so the numbers are comparable.
"""

import argparse
import os
import subprocess
import sys
import time

DEFAULT_RES = [85, 170, 213, 340, 425]
STEPS = 20
LAYERS = 40
# Explicit-stability time step per resolution (Earth, minutes); only the
# number of steps is timed, so the exact dt matters for stability only.
DT_MIN = {42: 30, 85: 15, 106: 12, 170: 8, 213: 6, 340: 4, 425: 3}


def mesh_shape(ndev):
  """Split ndev devices over the (x, y) horizontal axes as evenly as possible."""
  x = 1
  for d in range(1, int(ndev ** 0.5) + 1):
    if ndev % d == 0:
      x = d
  return (1, ndev // x, x)


def run_one(t_max, ndev):
  import jax
  import numpy as np
  from dinosaur import coordinate_systems, held_suarez, primitive_equations
  from dinosaur import primitive_equations_states, pytree_utils, scales
  from dinosaur import sigma_coordinates, spherical_harmonic, time_integration
  from dinosaur import xarray_utils
  import jax.numpy as jnp

  units = scales.units
  t0 = time.time()
  ms, peak, err = float('nan'), float('nan'), ''
  shape = mesh_shape(ndev)
  dev = jax.devices()
  device = f'{dev[0].platform}:{getattr(dev[0], "device_kind", "?")}'.replace(',', ' ')
  try:
    if ndev > len(dev):
      raise RuntimeError(f'asked for {ndev} devices, only {len(dev)} visible')
    mesh = None
    if ndev > 1:
      mesh = jax.sharding.Mesh(np.array(dev[:ndev]).reshape(shape),
                               axis_names=['z', 'x', 'y'])
    impl = spherical_harmonic.FastSphericalHarmonics
    grid = getattr(spherical_harmonic.Grid, f'T{t_max}')
    coords = coordinate_systems.CoordinateSystem(
        horizontal=grid(spherical_harmonics_impl=impl, spmd_mesh=mesh),
        vertical=sigma_coordinates.SigmaCoordinates.equidistant(LAYERS),
        spmd_mesh=mesh)
    physics_specs = primitive_equations.PrimitiveEquationsSpecs.from_si()
    init_fn, aux = primitive_equations_states.isothermal_rest_atmosphere(
        coords, physics_specs, p0=1e5 * units.pascal, p1=5e3 * units.pascal)
    state = init_fn(rng_key=jax.random.PRNGKey(0))
    ref_temps = aux[xarray_utils.REF_TEMP_KEY]
    orography = np.zeros(coords.horizontal.modal_shape, np.float32)  # flat
    dyn = primitive_equations.PrimitiveEquationsSigma(
        ref_temps, orography, coords, physics_specs)
    hs = held_suarez.HeldSuarezForcingSigma(coords, physics_specs, ref_temps)
    eq = time_integration.compose_equations([dyn, hs])
    dt = physics_specs.nondimensionalize(DT_MIN.get(t_max, 3) * units.minute)
    step = time_integration.imex_rk_sil3(eq, time_step=dt)
    advance = jax.jit(time_integration.repeated(step, STEPS))
    jax.block_until_ready(advance(state))
    compile_s = time.time() - t0
    s = time.time()
    out = jax.block_until_ready(advance(state))
    ms = (time.time() - s) / STEPS * 1000
    if not bool(jnp.isfinite(out.vorticity).all()):
      err = 'non-finite state after timed steps'
    stats = dev[0].memory_stats() or {}
    peak = stats.get('peak_bytes_in_use', float('nan')) / 1e9
  except Exception as e:  # report OOM etc. rather than crash the sweep
    err = f'{type(e).__name__}: {str(e)[:150]}'.replace(',', ';').replace('\n', ' ')
    compile_s = time.time() - t0
  return (f'{t_max},{ndev},{"x".join(map(str, shape))},fast,{ms:.2f},{peak:.2f},'
          f'{compile_s:.0f},{device},{err}')


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--res', type=int, nargs='+', default=DEFAULT_RES)
  ap.add_argument('--ndev', type=int, nargs='+', default=None,
                  help='device counts to test (default: 1 and all visible, if >1)')
  ap.add_argument('--out', default='bench_portable_earth.csv')
  ap.add_argument('--one', type=int, nargs=2, metavar=('T', 'NDEV'))
  a = ap.parse_args()
  if a.one:
    print('RESULT,' + run_one(*a.one), flush=True)
    return
  if a.ndev is None:
    import jax
    n = len(jax.devices())
    a.ndev = [1] if n == 1 else [1, n]
  header = 'T,ndev,mesh,impl,ms_per_step,peak_GB_dev0,compile_s,device,error'
  new = not os.path.exists(a.out)
  with open(a.out, 'a') as f:
    if new:
      f.write(header + '\n')
    print(header, flush=True)
    for t in a.res:
      for n in a.ndev:
        r = subprocess.run([sys.executable, os.path.abspath(__file__), '--one', str(t), str(n)],
                           capture_output=True, text=True)
        lines = [l for l in r.stdout.splitlines() if l.startswith('RESULT,')]
        line = lines[-1][7:] if lines else f'{t},{n},,,nan,nan,,,crashed: {r.stderr[-150:]!r}'.replace(',', ';', 0)
        print(line, flush=True)
        f.write(line + '\n'); f.flush()


if __name__ == '__main__':
  main()
