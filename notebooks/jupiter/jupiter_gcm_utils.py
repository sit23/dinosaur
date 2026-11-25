"""Shared helpers for the Jupiter GCM demo notebooks.

Both the Lian-Showman relaxation model and the grey-radiation model build
their grid, initial conditions, time stepper, and output-writing the same
way; this module factors that out so the notebooks can focus on the physics
that differs between them.
"""

import dataclasses
import functools
import glob
import json
import os
import time

import dinosaur
import jax
import jax.numpy as jnp
import numpy as np
import tree_math
import xarray

units = dinosaur.scales.units


def dimensionalize(
    physics_specs: dinosaur.units.SimUnitsProtocol,
    x: xarray.DataArray,
    unit: units.Unit,
) -> xarray.DataArray:
  """Dimensionalizes an `xarray.DataArray` of nondimensional values."""
  return xarray.apply_ufunc(
      functools.partial(physics_specs.dimensionalize, unit=unit), x
  )


def build_coords(
    layers: int = 60,
    scale_heights: int = 11,
    horizontal_grid: str = 'T42',
) -> 'dinosaur.coordinate_systems.CoordinateSystem':
  """Builds a Jupiter-appropriate coordinate system.

  Args:
    layers: number of vertical sigma levels.
    scale_heights: number of log-sigma scale heights spanned by the vertical
      grid (see `sigma_coordinates.SigmaCoordinates.equidistant_log`); a deep
      atmosphere like Jupiter's needs more scale heights than Earth to
      resolve both the upper atmosphere and the deep interior.
    horizontal_grid: horizontal spectral truncation, e.g. `'T42'`.

  Returns:
    A `CoordinateSystem` with no `spmd_mesh` set (single-device use).
  """
  horizontal = getattr(dinosaur.spherical_harmonic.Grid, horizontal_grid)()
  vertical = dinosaur.sigma_coordinates.SigmaCoordinates.equidistant_log(
      layers, scale_heights
  )
  return dinosaur.coordinate_systems.CoordinateSystem(
      horizontal=horizontal, vertical=vertical
  )


def initial_state(
    coords: 'dinosaur.coordinate_systems.CoordinateSystem',
    physics_specs: 'dinosaur.units.SimUnitsProtocol',
    p0: 'units.Quantity',
    p1: 'units.Quantity' = 5e3 * units.pascal,
    seed: int = 0,
):
  """Returns an initial `State`, reference temperatures, and orography.

  Uses an isothermal rest atmosphere with a small random surface-pressure
  perturbation, matching the standard Held-Suarez initialization approach.
  """
  initial_state_fn, aux_features = (
      dinosaur.primitive_equations_states.isothermal_rest_atmosphere(
          coords=coords, physics_specs=physics_specs, p0=p0, p1=p1
      )
  )
  rng_key = jax.random.PRNGKey(seed)
  state = initial_state_fn(rng_key)
  ref_temps = aux_features[dinosaur.xarray_utils.REF_TEMP_KEY]
  orography = dinosaur.primitive_equations.truncated_modal_orography(
      aux_features[dinosaur.xarray_utils.OROGRAPHY], coords
  )
  return state, ref_temps, orography


def sb81_full_sigma(boundaries) -> np.ndarray:
  """Isca/Simmons-Burridge full levels as sigma, for half levels `boundaries` (top 0):
  ln p_full = (p+ ln p+ - p- ln p-) / (p+ - p-) - 1, and p_full(1) = p_half(2) / e at a p = 0 top
  (press_and_geopot.F90, ln_top_level_factor = -1). Independent of surface pressure for sigma levels."""
  b = np.asarray(boundaries, dtype=np.float64)
  out = np.empty(len(b) - 1)
  out[0] = b[1] / np.e
  pm, pp = b[1:-1], b[2:]
  out[1:] = np.exp((pp * np.log(pp) - pm * np.log(pm)) / (pp - pm) - 1.0)
  return out


@dataclasses.dataclass(frozen=True)
class SB81SigmaCoordinates(dinosaur.sigma_coordinates.SigmaCoordinates):
  """Sigma levels whose `centers` are the Simmons-Burridge (Isca) full levels instead of the
  arithmetic midpoints. Used for the physics and output when the dycore is the hybrid (SB81) core
  with a = 0, so radiation/convection/drag/sponge see the same full-level pressures as Isca."""

  @property
  def centers(self) -> np.ndarray:
    return sb81_full_sigma(self.boundaries)


def trajectory_to_xarray(
    coords: 'dinosaur.coordinate_systems.CoordinateSystem',
    physics_specs: 'dinosaur.units.SimUnitsProtocol',
    trajectory,
    times: np.ndarray,
    ref_temps: np.ndarray,
) -> xarray.Dataset:
  """Converts a raw model trajectory into a dimensionalized `xarray.Dataset`."""
  dimensionalize_ = functools.partial(dimensionalize, physics_specs)

  trajectory_dict, _ = dinosaur.pytree_utils.as_dict(trajectory)
  # clip=False: exact u, v for the truncated state, as the dynamics use. The
  # default clip=True drops the n = L+1 part of u cos(lat) and puts a spurious
  # EKE spike on the pole-most rows (heatflux_paper/polerow_diagnosis.md).
  u, v = dinosaur.spherical_harmonic.vor_div_to_uv_nodal(
      coords.horizontal, trajectory.vorticity, trajectory.divergence,
      clip=False,
  )

  trajectory_dict.update({
      'u': dimensionalize_(u, units.meter / units.second),
      'v': dimensionalize_(v, units.meter / units.second),
      'vorticity': dimensionalize_(trajectory.vorticity, 1 / units.second),
      'divergence': dimensionalize_(trajectory.divergence, 1 / units.second),
  })
  nodal_fields = dinosaur.coordinate_systems.maybe_to_nodal(
      trajectory_dict, coords=coords
  )
  ds = dinosaur.xarray_utils.data_to_xarray(
      nodal_fields, coords=coords, times=times
  )
  # Newer upstream grids carry None-valued attrs (e.g. basis_as_jax_arrays),
  # which netCDF cannot store; drop them.
  ds.attrs = {k: v for k, v in ds.attrs.items() if v is not None}

  ds['surface_pressure'] = dimensionalize_(
      np.exp(ds.log_surface_pressure[:, 0, :, :]), units.pascal
  )
  temperature = dinosaur.xarray_utils.temperature_variation_to_absolute(
      ds.temperature_variation.data, ref_temps
  )
  ds = ds.assign(
      temperature=(
          ds.temperature_variation.dims,
          dimensionalize_(temperature, units.degK),
      )
  )

  total_layer_ke = coords.horizontal.integrate(u**2 + v**2)
  total_ke_cumulative = dinosaur.sigma_coordinates.cumulative_sigma_integral(
      total_layer_ke, coords.vertical, axis=-1
  )
  ds = ds.assign(
      total_kinetic_energy=(
          ('time',),
          dimensionalize_(
              total_ke_cumulative[..., -1],
              units.meter**2 / units.second**2,
          ),
      )
  )
  return ds


def run_integration(
    equations,
    coords: 'dinosaur.coordinate_systems.CoordinateSystem',
    physics_specs: 'dinosaur.units.SimUnitsProtocol',
    initial_state,
    ref_temps: np.ndarray,
    dt_si: 'units.Quantity' = 10 * units.minute,
    save_every: 'units.Quantity' = 1 * units.day,
    total_time: 'units.Quantity' = 1 * units.day,
    filter_tau: float = 0.0087504,
    filter_order: float = 1.5,
    filter_cutoff: float = 0.8,
):
  """Runs a short forward integration and returns a dimensionalized dataset.

  `equations` should be a single equation system or a list to be combined
  with `time_integration.compose_equations` (e.g.
  `[primitive_equations, forcing]`).
  """
  if isinstance(equations, (list, tuple)):
    equations = dinosaur.time_integration.compose_equations(list(equations))

  dt = physics_specs.nondimensionalize(dt_si)
  inner_steps = int(save_every / dt_si)
  outer_steps = int(total_time / save_every)

  step_fn = dinosaur.time_integration.imex_rk_sil3(equations, dt)
  filters = [
      dinosaur.time_integration.exponential_step_filter(
          coords.horizontal,
          dt,
          tau=filter_tau,
          order=filter_order,
          cutoff=filter_cutoff,
      ),
  ]
  step_fn = dinosaur.time_integration.step_with_filters(step_fn, filters)

  integrate_fn = jax.jit(
      dinosaur.time_integration.trajectory_from_step(
          step_fn, outer_steps=outer_steps, inner_steps=inner_steps
      )
  )

  times = save_every * np.arange(1, outer_steps + 1)

  print(f'Running on device(s): {jax.devices()}')
  start_time = time.time()
  final_state, trajectory = jax.block_until_ready(integrate_fn(initial_state))
  elapsed = time.time() - start_time
  print(f'Integration took {elapsed:.1f}s for {outer_steps * inner_steps} steps')

  ds = trajectory_to_xarray(
      coords, physics_specs, jax.device_get(trajectory), times, ref_temps
  )
  return final_state, ds, elapsed


def build_model_equations(
    model_name: str,
    coords: 'dinosaur.coordinate_systems.CoordinateSystem',
    physics_specs: 'dinosaur.units.SimUnitsProtocol',
    ref_temps: np.ndarray,
    orography,
    p0: 'units.Quantity',
    forcing_kwargs: dict | None = None,
    drag_kwargs: dict | None = None,
):
  """Builds the `[primitive, forcing(s)]` equations list for a named model.

  `forcing_kwargs`, if given, are passed through to the forcing's
  constructor (in addition to `p0`) -- e.g. to override `dTy` on
  `held_suarez` without otherwise touching its canonical defaults.

  `drag_kwargs` (`'grey_radiation'` only): if given, adds
  `dinosaur.rayleigh_bottom_drag.RayleighBottomDrag` (Isca's near-surface
  Rayleigh drag, ported -- see that module's docstring) as an extra
  equations-list term, with these kwargs passed to its constructor -- e.g.
  `{'zero_eq_drag': True}` for Isca's actual reference setting, or
  `{'zero_eq_drag': False}` for the drag-everywhere variant. `None`
  (default) omits the term entirely, exactly reproducing every existing
  grey-radiation script's behavior (no drag of any kind).
  """
  forcing_kwargs = forcing_kwargs or {}
  primitive = dinosaur.primitive_equations.PrimitiveEquations(
      ref_temps, orography, coords, physics_specs
  )
  if model_name == 'lian_showman':
    forcing = dinosaur.held_suarez.LianShowmanForcing(
        coords=coords,
        physics_specs=physics_specs,
        reference_temperature=ref_temps,
        p0=p0,
        **forcing_kwargs,
    )
    return [primitive, forcing]
  elif model_name == 'held_suarez':
    # Standard (Earth-parameterized) Held-Suarez forcing -- kf/ka/ks/minT/
    # maxT/dTy/dThz/sigma_b are left at their canonical defaults unless
    # overridden via forcing_kwargs; only p0 is overridden by default, so
    # the forcing's "surface" (sigma=1) lines up with this model's actual
    # surface pressure instead of Earth's ~1e5 Pa. This isolates the
    # dynamical core (with Jupiter's radius/rotation/gravity) from the
    # Lian-Showman forcing's specific structure.
    forcing = dinosaur.held_suarez.HeldSuarezForcingSigma(
        coords=coords,
        physics_specs=physics_specs,
        reference_temperature=ref_temps,
        p0=p0,
        **forcing_kwargs,
    )
    return [primitive, forcing]
  elif model_name == 'grey_radiation':
    # `forcing_kwargs` here overrides GiantPlanetGreyRadiation's constructor
    # args (in addition to p0) -- e.g. a latitude-dependent `flux_heat_gp`
    # callable for Phase 3's polar-enhanced-flux experiments.
    radiation = dinosaur.grey_radiation.GiantPlanetGreyRadiation(
        coords=coords,
        physics_specs=physics_specs,
        reference_temperature=ref_temps,
        p0=p0,
        **forcing_kwargs,
    )
    convection = dinosaur.dry_convection.DryConvectiveAdjustment(
        coords=coords,
        physics_specs=physics_specs,
        reference_temperature=ref_temps,
    )
    equations = [primitive, radiation, convection]
    if drag_kwargs is not None:
      drag = dinosaur.rayleigh_bottom_drag.RayleighBottomDrag(
          coords=coords, physics_specs=physics_specs, **drag_kwargs,
      )
      equations.append(drag)
    return equations
  else:
    raise ValueError(f'unknown model_name {model_name!r}')


def benchmark_resolution(
    model_name: str,
    max_wavenumber: int,
    gaussian_nodes: int,
    dt_si: 'units.Quantity',
    p0: 'units.Quantity' = 25e5 * units.pascal,
    layers: int = 60,
    scale_heights: int = 11,
    benchmark_steps: int = 30,
    filter_tau: float = 0.0087504,
    filter_order: float = 1.5,
    filter_cutoff: float = 0.8,
) -> dict:
  """Benchmarks ms/step for one model at one horizontal resolution.

  Times a single compiled `benchmark_steps`-step advance, called twice: the
  first call triggers JIT compilation (untimed), the second reuses the
  compiled executable and is what's timed -- so this measures steady-state
  execution throughput, not one-off compile cost.

  Returns a dict of results; on failure (e.g. GPU OOM at high resolution)
  `result['error']` is set and `result['ms_per_step']` is `None` -- callers
  doing a resolution sweep should stop escalating resolution when this
  happens rather than trying successively larger (and slower-to-fail)
  resolutions.
  """
  result = {
      'model': model_name,
      'max_wavenumber': max_wavenumber,
      'gaussian_nodes': gaussian_nodes,
      'dt_si_seconds': dt_si.to(units.second).magnitude,
      'ms_per_step': None,
      'error': None,
  }
  try:
    horizontal = dinosaur.spherical_harmonic.Grid.construct(
        max_wavenumber=max_wavenumber, gaussian_nodes=gaussian_nodes
    )
    vertical = dinosaur.sigma_coordinates.SigmaCoordinates.equidistant_log(
        layers, scale_heights
    )
    coords = dinosaur.coordinate_systems.CoordinateSystem(
        horizontal=horizontal, vertical=vertical
    )
    result['longitude_nodes'] = horizontal.longitude_nodes
    result['latitude_nodes'] = horizontal.latitude_nodes

    physics_specs = (
        dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si()
    )
    state, ref_temps, orography = initial_state(coords, physics_specs, p0=p0)
    equations = dinosaur.time_integration.compose_equations(
        build_model_equations(
            model_name, coords, physics_specs, ref_temps, orography, p0
        )
    )

    dt = physics_specs.nondimensionalize(dt_si)
    step_fn = dinosaur.time_integration.imex_rk_sil3(equations, dt)
    filters = [
        dinosaur.time_integration.exponential_step_filter(
            coords.horizontal,
            dt,
            tau=filter_tau,
            order=filter_order,
            cutoff=filter_cutoff,
        ),
    ]
    step_fn = dinosaur.time_integration.step_with_filters(step_fn, filters)
    advance_fn = jax.jit(
        dinosaur.time_integration.trajectory_from_step(
            step_fn, outer_steps=1, inner_steps=benchmark_steps
        )
    )

    jax.block_until_ready(advance_fn(state))  # compile, untimed
    start = time.time()
    jax.block_until_ready(advance_fn(state))  # timed, reuses compiled cache
    elapsed = time.time() - start

    result['ms_per_step'] = elapsed / benchmark_steps * 1000
    result['benchmark_wall_seconds'] = elapsed
  except Exception as e:  # pylint: disable=broad-except
    result['error'] = f'{type(e).__name__}: {e}'
  return result


def implied_wall_time(
    result: dict, total_time_si: 'units.Quantity' = 3 * units.day
) -> float | None:
  """Implied wall-clock seconds to simulate `total_time_si` at this resolution.

  Extrapolated from `benchmark_resolution`'s steady-state ms/step, rather
  than actually run to `total_time_si` -- at high resolution the step count
  needed (with a CFL-limited timestep) makes a literal run impractically
  slow, and per-step cost is stable enough that a short benchmark is
  representative.
  """
  if result.get('ms_per_step') is None:
    return None
  n_steps = int(
      np.ceil(total_time_si.to(units.second).magnitude / result['dt_si_seconds'])
  )
  return result['ms_per_step'] * n_steps / 1000


def resolution_scaling_sweep(
    model_name: str,
    resolutions: list[tuple[int, int, 'units.Quantity']],
    p0: 'units.Quantity' = 25e5 * units.pascal,
    layers: int = 60,
    scale_heights: int = 11,
    total_time_si: 'units.Quantity' = 3 * units.day,
    benchmark_steps: int = 30,
) -> list[dict]:
  """Benchmarks `model_name` over increasing resolutions, stopping on failure.

  Args:
    model_name: 'lian_showman' or 'grey_radiation'.
    resolutions: `(max_wavenumber, gaussian_nodes, dt_si)` tuples in
      increasing-resolution order; `dt_si` should be halved each time
      resolution doubles to keep the CFL number roughly constant.
    total_time_si: simulated duration each resolution's implied wall time is
      extrapolated to.
    benchmark_steps: number of steps actually timed at each resolution.

  Returns:
    List of result dicts, one per resolution attempted (including the first
    failure, if any, with `error` set and `ms_per_step`/implied time `None`).
  """
  results = []
  for max_wavenumber, gaussian_nodes, dt_si in resolutions:
    print(
        f'{model_name}: max_wavenumber={max_wavenumber}, '
        f'gaussian_nodes={gaussian_nodes}, dt={dt_si}'
    )
    result = benchmark_resolution(
        model_name,
        max_wavenumber,
        gaussian_nodes,
        dt_si,
        p0=p0,
        layers=layers,
        scale_heights=scale_heights,
        benchmark_steps=benchmark_steps,
    )
    result['implied_wall_seconds'] = implied_wall_time(result, total_time_si)
    results.append(result)
    if result['error'] is not None:
      print(f'  FAILED: {result["error"]}')
      print('  stopping sweep: further resolutions would likely also fail')
      break
    print(
        f'  ms/step={result["ms_per_step"]:.2f}, '
        f'implied wall time={result["implied_wall_seconds"]:.1f}s'
    )
  return results


def _state_to_numpy_dict(
    state: 'dinosaur.primitive_equations.State',
) -> dict[str, np.ndarray]:
  return {
      'vorticity': np.asarray(jax.device_get(state.vorticity)),
      'divergence': np.asarray(jax.device_get(state.divergence)),
      'temperature_variation': np.asarray(
          jax.device_get(state.temperature_variation)
      ),
      'log_surface_pressure': np.asarray(
          jax.device_get(state.log_surface_pressure)
      ),
  }


def save_checkpoint(path: str, state, metadata: dict) -> None:
  """Atomically saves raw model state + run metadata to `path` (a .npz file).

  Writes to `{path}.tmp` then `os.replace`s it into place, so a process
  killed mid-write leaves the previous checkpoint (if any) intact rather
  than a corrupt one.
  """
  arrays = _state_to_numpy_dict(state)
  tmp_path = f'{path}.tmp'
  # `np.savez` silently appends `.npz` to string paths that don't already end
  # in it (including `...npz.tmp`), which would break the atomic-rename
  # below -- pass a file handle instead, which it writes to as-is.
  with open(tmp_path, 'wb') as f:
    np.savez(f, metadata_json=json.dumps(metadata), **arrays)
  os.replace(tmp_path, path)


def load_checkpoint(
    path: str,
) -> tuple['dinosaur.primitive_equations.State', dict]:
  """Loads a checkpoint saved by `save_checkpoint`. Returns `(state, metadata)`."""
  data = np.load(path)
  state = dinosaur.primitive_equations.State(
      vorticity=jnp.asarray(data['vorticity']),  # pyrefly: ignore[unexpected-keyword]
      divergence=jnp.asarray(data['divergence']),  # pyrefly: ignore[unexpected-keyword]
      temperature_variation=jnp.asarray(  # pyrefly: ignore[unexpected-keyword]
          data['temperature_variation']
      ),
      log_surface_pressure=jnp.asarray(  # pyrefly: ignore[unexpected-keyword]
          data['log_surface_pressure']
      ),
  )
  metadata = json.loads(data['metadata_json'].item())
  return state, metadata


def per_field_horizontal_diffusion_step_filter(
    grid: 'dinosaur.spherical_harmonic.Grid',
    dt: float,
    tau: float,
    order: int,
    field_name: str,
):
  """Like `dinosaur.time_integration.horizontal_diffusion_step_filter`, but
  damps only one named field of `primitive_equations.State`, leaving the
  rest of the state untouched.

  dinosaur's own `horizontal_diffusion_filter` applies its scaling to every
  leaf of the state pytree with a matching shape -- in practice, vorticity,
  divergence and temperature_variation all get hit with the *same*
  (tau, order), since we've only ever called it once per step. SPEEDY/ECHAM/
  jax-gcm instead run three independent filters, one per field, with
  divergence damped much harder (short tau, low/del^2 order -- it's the
  field most directly coupled to fast gravity-wave/numerical noise) than
  vorticity and temperature (longer tau, higher/del^4 order, to avoid
  smearing the actual balanced circulation). This is that per-field version;
  call it three times (once per field) and pass all three to
  `step_with_filters`.

  Args:
    grid: the `spherical_harmonic.Grid` to use for the computation.
    dt: size of the time step to be used for each filter application.
    tau: timescale over which the top mode decreases by a factor of e^-1.
    order: polynomial order of the filter (1 = del^2, 2 = del^4, ...).
    field_name: which `State` field to damp, e.g. 'divergence', 'vorticity',
      'temperature_variation'.

  Returns:
    A function that accepts `(u, u_next)` and returns `u_next` with only
    `field_name` replaced by its filtered value.
  """
  eigenvalues = grid.laplacian_eigenvalues
  scale = dt / (tau * abs(eigenvalues[-1]) ** order)
  scaling = jnp.exp(-scale * (-eigenvalues) ** order)

  def filter_fn(u, u_next):
    del u  # unused
    old_value = getattr(u_next, field_name)
    new_value = scaling * old_value
    return dataclasses.replace(u_next, **{field_name: new_value})

  return filter_fn


def ke_conserving_vor_div_step_filter(
    grid: 'dinosaur.spherical_harmonic.Grid',
    dt: float,
    div_tau: float,
    div_order: int,
    vor_tau: float,
    vor_order: int,
    cp: float,
    edge_n0: int | None = None,
    edge_tau: float | None = None,
    edge_order: int = 2,
    uniform_dsigma: 'np.ndarray | None' = None,
):
  """Per-field diffusion of divergence and vorticity that returns the kinetic
  energy it removes as heat, locally (per grid point and level).

  uniform_dsigma (layer sigma thicknesses): if given, the KE loss is instead
  returned Isca-style (spectral_dynamics do_energy_correction) as ONE globally
  uniform temperature increment, c = <dKE>_mass / cp, the mass-weighted
  (ps * dsigma * area) global mean, added to every level and point.

  dKE = KE(before) - KE(after) is computed on the nodal grid from the true
  (u, v) (clip=False, so the top mode, which is damped hardest, is
  included); temperature_variation gains to_modal(dKE / cp). Pointwise dKE
  can be negative; that is the usual frictional-heating form and is
  mass-consistent because surface pressure is not filtered here. Run the
  temperature filter BEFORE this one, so the returned heat is not itself
  smoothed by it. All quantities are nondimensional (cp = R / kappa).

  Optional edge cutoff (edge_n0, edge_tau): vorticity and divergence are also
  multiplied by exp(-dt/edge_tau * ((n - edge_n0)/(n_max - edge_n0))**edge_order)
  for total wavenumber n > edge_n0 (n_max = last retained n), and 1 below. It
  targets the parity-locked truncation-edge mode (heatflux_paper/
  noise_minus8.md) without touching n <= edge_n0. Its KE loss is returned as
  heat too.
  """
  edge = None
  if edge_n0 is not None:
    _, n_tot = grid.modal_axes
    n_max = grid.total_wavenumbers - 2  # last retained n (the top row is padding)
    x = np.clip((n_tot - edge_n0) / (n_max - edge_n0), 0, None)
    edge = jnp.asarray(np.exp(-dt / edge_tau * x**edge_order))
  div_filter = per_field_horizontal_diffusion_step_filter(
      grid, dt, tau=div_tau, order=div_order, field_name='divergence')
  vor_filter = per_field_horizontal_diffusion_step_filter(
      grid, dt, tau=vor_tau, order=vor_order, field_name='vorticity')

  def ke(state):
    u, v = dinosaur.spherical_harmonic.vor_div_to_uv_nodal(
        grid, state.vorticity, state.divergence, clip=False)
    return 0.5 * (u**2 + v**2)

  def filter_fn(u, u_next):
    ke_before = ke(u_next)
    filtered = vor_filter(u, div_filter(u, u_next))
    if edge is not None:
      filtered = dataclasses.replace(
          filtered, vorticity=filtered.vorticity * edge,
          divergence=filtered.divergence * edge)
    dke = ke_before - ke(filtered)
    if uniform_dsigma is not None:
      ps = jnp.exp(grid.to_nodal(u_next.log_surface_pressure))  # [1, lon, lat]
      dsig = jnp.asarray(uniform_dsigma, dke.dtype)[:, None, None]
      c = grid.integrate((dke * ps * dsig).sum(0)) / grid.integrate(ps[0]) / cp
      heat = dinosaur.spherical_harmonic.add_constant(
          jnp.zeros_like(filtered.temperature_variation), c)
    else:
      heat = grid.to_modal(dke / cp)
    return dataclasses.replace(
        filtered, temperature_variation=filtered.temperature_variation + heat)

  return filter_fn


def _sil3_tableau():
  """The SIL3 Butcher tableau, captured from dinosaur's own imex_rk_sil3."""
  ti = dinosaur.time_integration
  captured = {}
  orig = ti.imex_runge_kutta
  ti.imex_runge_kutta = lambda tableau, equation, time_step: captured.setdefault('t', tableau)
  try:
    ti.imex_rk_sil3(None, 1.0)
  finally:
    ti.imex_runge_kutta = orig
  return captured['t']


def shift_t00(state, offset, sign=1):
  """Adds sign * offset[level] to temperature_variation[..., level, 0, 0]."""
  t = state.temperature_variation
  return dataclasses.replace(
      state, temperature_variation=t.at[..., 0, 0].add(sign * jnp.asarray(offset, t.dtype)))


def imex_rk_sil3_t00_offset(equation, time_step, t00_offset):
  """SIL3 step on a carrier state whose temperature_variation l=0 coefficients
  are stored relative to the per-level constants `t00_offset` (C, [levels]).

  Why: with T_var ~100-170 K below ref_temps, the l=0 coefficient's float32 ulp
  (~6e-5 K) exceeds the per-step global-mean tendency near equilibrium, so
  `y0 + increment` rounds the global-mean heating to zero every step (see
  heatflux_paper/float32_deadband.md). Here every stage is evaluated on the full
  state y' + C exactly as in dinosaur's imex_runge_kutta, but the increment is
  added to the small carrier y'. Equations, semi-implicit operator and filters
  are unchanged (the per-field filters scale l=0 by exactly 1).
  """
  tab = _sil3_tableau()
  dt = time_step
  F = tree_math.unwrap(equation.explicit_terms)
  G = tree_math.unwrap(equation.implicit_terms)
  G_inv = tree_math.unwrap(equation.implicit_inverse, vector_argnums=0)
  a_ex, a_im, b_ex, b_im = tab.a_ex, tab.a_im, tab.b_ex, tab.b_im
  n = len(b_ex)

  @tree_math.wrap
  def increment(y0):
    f, g = [None] * n, [None] * n
    f[0], g[0] = F(y0), G(y0)
    for i in range(1, n):
      ex = dt * sum(a_ex[i-1][j] * f[j] for j in range(i) if a_ex[i-1][j])
      im = dt * sum(a_im[i-1][j] * g[j] for j in range(i) if a_im[i-1][j])
      Y = G_inv(y0 + ex + im, dt * a_im[i-1][i])
      if any(a_ex[j][i] for j in range(i, n - 1)) or b_ex[i]:
        f[i] = F(Y)
      if any(a_im[j][i] for j in range(i, n - 1)) or b_im[i]:
        g[i] = G(Y)
    return (dt * sum(b_ex[j] * f[j] for j in range(n) if b_ex[j])
            + dt * sum(b_im[j] * g[j] for j in range(n) if b_im[j]))

  def step_fn(y_carrier):
    inc = increment(shift_t00(y_carrier, t00_offset))
    return jax.tree_util.tree_map(lambda a, b: a + b, y_carrier, inc)

  return step_fn


def conserve_global_mean_ps_step_filter():
  """Resets the global-mean (l=0, m=0) mode of log_surface_pressure to its
  pre-step value after every filter application, preventing spurious mass
  drift from repeated spectral filtering. Ported from jax-gcm's
  `_conserve_global_mean_ps` (jcm/dycore/dinosaur/dycore.py); cheap, and
  unrelated to the polar-instability mechanism specifically, but good
  hygiene for a long integration and easy to add alongside the real fix.
  """
  def filter_fn(u, u_next):
    new_lsp = u_next.log_surface_pressure.at[..., 0, 0].set(
        u.log_surface_pressure[..., 0, 0]
    )
    return dataclasses.replace(u_next, log_surface_pressure=new_lsp)

  return filter_fn


def _exact_ratio(numerator: float, denominator: float, num_name: str, den_name: str) -> int:
  """Returns `numerator / denominator` as an int, or raises if not exact."""
  ratio = numerator / denominator
  if abs(ratio - round(ratio)) > 1e-6:
    raise ValueError(
        f'{num_name} ({numerator}) must be an exact multiple of {den_name} '
        f'({denominator}), got a ratio of {ratio}.'
    )
  return round(ratio)


def run_integration_chunked(
    equations,
    coords: 'dinosaur.coordinate_systems.CoordinateSystem',
    physics_specs: 'dinosaur.units.SimUnitsProtocol',
    initial_state,
    ref_temps: np.ndarray,
    output_dir: str,
    exp_name: str,
    dt_si: 'units.Quantity' = 10 * units.minute,
    save_every: 'units.Quantity' = 1 * units.day,
    checkpoint_every: 'units.Quantity' = 50 * units.day,
    total_time: 'units.Quantity' = 1000 * units.day,
    filter_type: str = 'exponential',
    filter_tau: float = 0.0087504,
    filter_order: float = 1.5,
    filter_cutoff: float = 0.8,
    div_tau: 'units.Quantity | None' = None,
    div_order: int = 1,
    vor_tau: 'units.Quantity | None' = None,
    vor_order: int = 2,
    temp_tau: 'units.Quantity | None' = None,
    temp_order: int = 2,
    resume: bool = True,
    extra_filters: list | None = None,
    t00_offset: bool = False,
    edge_n0: int | None = None,
    edge_tau: 'units.Quantity | None' = None,
    edge_order: int = 2,
    ke_return: str = 'local',
):
  """Runs a long integration in checkpointed chunks.

  Unlike `run_integration`, which accumulates the entire trajectory in
  memory for the whole run and only touches disk (if at all) at the very
  end, this never holds more than one chunk's worth of trajectory in
  memory, and is safe to kill and resume: with `resume=True` (the default),
  a restart picks up from the last *completed* chunk's checkpoint rather
  than starting over -- provided the run configuration (resolution, dt,
  etc.) matches what's recorded in the checkpoint, which is checked
  explicitly rather than silently trusted.

  A process killed mid-chunk loses at most that one chunk's compute (i.e.
  up to `checkpoint_every` of simulated time); checkpoints and chunk output
  files are only written after a chunk fully completes.

  If the model state goes non-finite (NaN/Inf) partway through, this stops
  and raises `FloatingPointError` after that chunk's diagnostics/checkpoint
  are written (rather than silently continuing to burn compute on a
  NaN-contaminated trajectory, which JAX does not raise on by default) --
  checked once per chunk, not every step.

  Output layout in `output_dir`:
    `{exp_name}_chunk_0000.nc`, `{exp_name}_chunk_0001.nc`, ... -- one
      netCDF file of diagnostics per completed chunk, sampled every
      `save_every`. Load them together with `load_chunked_output`.
    `{exp_name}_checkpoint.npz` -- raw model state + metadata for the most
      recently *completed* chunk; overwritten (atomically) after each one.

  Args:
    equations: single equation system, or list to compose (e.g.
      `[primitive_equations, forcing]`).
    coords, physics_specs, initial_state, ref_temps: as in `run_integration`.
      `initial_state` is only used for a fresh start; if a matching
      checkpoint exists and `resume=True`, the checkpointed state is used
      instead.
    output_dir: directory for chunk/checkpoint files; created if missing.
    exp_name: filename prefix for output files.
    dt_si: integration timestep.
    save_every: interval between saved diagnostic snapshots within a chunk.
    checkpoint_every: simulated-time length of one chunk -- how often
      progress is flushed to disk. Must be an exact multiple of `save_every`.
    total_time: total simulated duration. Must be an exact multiple of
      `checkpoint_every`.
    filter_type: 'exponential' (default -- damping is a function of
      normalized total wavenumber k=l/lmax, zero below `filter_cutoff`),
      'horizontal_diffusion' (a del^(2*filter_order) hyperdiffusion, the
      same style Isca's spectral core uses as its sole horizontal damping:
      a pure power law in the actual Laplacian eigenvalue, no cutoff --
      every wavenumber is damped, `filter_tau` is the e-folding time at the
      truncation limit and `filter_cutoff` is ignored), or
      'per_field_diffusion' (SPEEDY/ECHAM/jax-gcm style: three independent
      `horizontal_diffusion`-style filters -- divergence, vorticity,
      temperature_variation -- each with its own (tau, order) via
      `div_tau`/`div_order` etc., instead of one filter applied uniformly to
      the whole state. Divergence defaults to a much shorter timescale/lower
      order than vorticity/temperature, matching SPEEDY's defaults (2h/12h/
      24h at del^2/del^4/del^4) -- divergence carries the fast gravity-wave/
      numerical-noise modes, so damping it hard while leaving the balanced
      vorticity and temperature comparatively free controls noise without
      smearing the actual circulation. Also applies
      `conserve_global_mean_ps_step_filter` (jax-gcm's mass-conservation
      safeguard). `filter_tau`/`filter_order`/`filter_cutoff` are ignored
      for this filter_type.
    filter_tau, filter_order, filter_cutoff: spectral filter parameters,
      used when filter_type is 'exponential' or 'horizontal_diffusion'.
    div_tau, vor_tau, temp_tau: per-field damping timescales, used only when
      filter_type='per_field_diffusion'. Each defaults to SPEEDY's Earth
      value (2h/12h/24h respectively) if left as `None` -- a starting point
      calibrated for Earth's rotation rate and resolution, not re-derived
      for Jupiter, so worth revisiting if this doesn't immediately fix
      things.
    div_order, vor_order, temp_order: per-field damping orders (1=del^2,
      2=del^4, ...), used only when filter_type='per_field_diffusion'.
    resume: if `True` (default) and a matching checkpoint exists, continue
      from it instead of starting over.
    extra_filters: additional `state -> state` step filters (e.g.
      `vertical_diffusion.make_step_filter`'s output), applied after the
      spectral filter(s) selected by `filter_type`. `None` (default)
      reproduces every existing driver script's behavior exactly. Whether
      this was `None` or not is recorded in the resume-compatibility
      `config` (see below) -- switching it on/off is caught on resume, but
      changes to an extra filter's own internal parameters are not (they
      aren't easily hashable/comparable generically).

  Returns:
    The final model `State` after `total_time`.
  """
  if isinstance(equations, (list, tuple)):
    equations = dinosaur.time_integration.compose_equations(list(equations))

  os.makedirs(output_dir, exist_ok=True)
  checkpoint_path = os.path.join(output_dir, f'{exp_name}_checkpoint.npz')

  save_every_days = save_every.to(units.day).magnitude
  checkpoint_every_days = checkpoint_every.to(units.day).magnitude
  total_time_days = total_time.to(units.day).magnitude

  outer_steps_per_chunk = _exact_ratio(
      checkpoint_every_days, save_every_days, 'checkpoint_every', 'save_every'
  )
  n_chunks = _exact_ratio(
      total_time_days, checkpoint_every_days, 'total_time', 'checkpoint_every'
  )
  inner_steps = int(save_every / dt_si)

  # `total_time` is deliberately excluded from this compatibility config:
  # extending (or shrinking) the target duration of a resumed run is a
  # legitimate operational choice, not a sign the checkpoint doesn't match
  # -- everything else here changes the per-step physics/numerics or the
  # shape of the checkpointed state, and so must match exactly to resume.
  config = {
      'dt_si_seconds': dt_si.to(units.second).magnitude,
      'save_every_days': save_every_days,
      'checkpoint_every_days': checkpoint_every_days,
      'longitude_wavenumbers': coords.horizontal.longitude_wavenumbers,
      'total_wavenumbers': coords.horizontal.total_wavenumbers,
      'longitude_nodes': coords.horizontal.longitude_nodes,
      'latitude_nodes': coords.horizontal.latitude_nodes,
      'layers': coords.vertical.layers,
      # Layer *count* alone doesn't catch a SCALE_HEIGHTS-only change (e.g.
      # equidistant_log(60, 11) vs equidistant_log(60, 6) both have 60
      # layers but different sigma boundaries) -- without this, resuming
      # would silently load a checkpoint computed on the wrong vertical
      # grid instead of raising below. Converted to a plain list of native
      # floats since this dict is JSON-serialized by save_checkpoint, which
      # can't handle a numpy array directly.
      'vertical_boundaries': [
          float(b) for b in coords.vertical.boundaries
      ],
      'filter_type': filter_type,
      **({'ke_return': ke_return} if ke_return != 'local' else {}),
      'has_extra_filters': bool(extra_filters),
  }
  if t00_offset:
    config['t00_offset'] = True

  start_chunk = 0
  state = initial_state
  if os.path.exists(checkpoint_path):
    if resume:
      state, saved_meta = load_checkpoint(checkpoint_path)
      mismatched = {
          k: (saved_meta.get(k), v)
          for k, v in config.items()
          if saved_meta.get(k) != v
      }
      if mismatched:
        raise ValueError(
            f'Checkpoint at {checkpoint_path} does not match the requested '
            f'run configuration: {mismatched}. Use a different exp_name/'
            f'output_dir for this configuration, or resume=False to '
            f'overwrite it and start over.'
        )
      start_chunk = saved_meta['chunks_completed']
      if start_chunk >= n_chunks:
        print(f'Checkpoint already covers all {n_chunks} chunks; nothing to do.')
        return state
      print(
          f'Resuming from checkpoint: {start_chunk}/{n_chunks} chunks already '
          f'done ({start_chunk * checkpoint_every_days:.0f} of '
          f'{total_time_days:.0f} days).'
      )
    else:
      print(f'resume=False: overwriting existing checkpoint at {checkpoint_path}.')

  dt = physics_specs.nondimensionalize(dt_si)
  if t00_offset:
    t00_c = np.asarray(state.temperature_variation)[:, 0, 0].astype(np.float32)  # per-level C
    step_fn = imex_rk_sil3_t00_offset(equations, dt, t00_c)
    state = shift_t00(state, t00_c, -1)  # carrier: l=0 of T stored relative to C
    print(f't00_offset on: C {t00_c.min():.2f}..{t00_c.max():.2f} (nondim)', flush=True)
  else:
    step_fn = dinosaur.time_integration.imex_rk_sil3(equations, dt)
  if filter_type == 'exponential':
    filters = [
        dinosaur.time_integration.exponential_step_filter(
            coords.horizontal,
            dt,
            tau=filter_tau,
            order=filter_order,
            cutoff=filter_cutoff,
        ),
    ]
  elif filter_type == 'horizontal_diffusion':
    filters = [
        dinosaur.time_integration.horizontal_diffusion_step_filter(
            coords.horizontal,
            dt,
            tau=filter_tau,
            order=filter_order,
        ),
    ]
  elif filter_type in ('per_field_diffusion', 'per_field_diffusion_keheat'):
    div_tau_nondim = physics_specs.nondimensionalize(
        div_tau if div_tau is not None else 2 * units.hour
    )
    vor_tau_nondim = physics_specs.nondimensionalize(
        vor_tau if vor_tau is not None else 12 * units.hour
    )
    temp_tau_nondim = physics_specs.nondimensionalize(
        temp_tau if temp_tau is not None else 24 * units.hour
    )
    if filter_type == 'per_field_diffusion_keheat':
      filters = [
          conserve_global_mean_ps_step_filter(),
          per_field_horizontal_diffusion_step_filter(
              coords.horizontal, dt, tau=temp_tau_nondim, order=temp_order,
              field_name='temperature_variation',
          ),
          ke_conserving_vor_div_step_filter(
              coords.horizontal, dt, div_tau_nondim, div_order,
              vor_tau_nondim, vor_order, cp=physics_specs.R / physics_specs.kappa,
              edge_n0=edge_n0, edge_order=edge_order,
              uniform_dsigma=(np.asarray(coords.vertical.layer_thickness)
                              if ke_return == 'uniform' else None),
              edge_tau=None if edge_n0 is None else physics_specs.nondimensionalize(edge_tau),
          ),
      ]
    else:
      filters = [
          conserve_global_mean_ps_step_filter(),
          per_field_horizontal_diffusion_step_filter(
              coords.horizontal, dt, tau=div_tau_nondim, order=div_order,
              field_name='divergence',
          ),
          per_field_horizontal_diffusion_step_filter(
              coords.horizontal, dt, tau=vor_tau_nondim, order=vor_order,
              field_name='vorticity',
          ),
          per_field_horizontal_diffusion_step_filter(
              coords.horizontal, dt, tau=temp_tau_nondim, order=temp_order,
              field_name='temperature_variation',
          ),
      ]
  else:
    raise ValueError(f'unknown filter_type {filter_type!r}')
  if extra_filters:
    if t00_offset:
      # Extra filters (e.g. vertical diffusion) need the TRUE temperature: run them on
      # unshifted copies and add only their increments to the carrier, so the carrier's
      # small l=0 values keep their float32 precision (a filter that leaves T alone adds
      # exactly zero to T).
      def _unshifted(f):
        def g(u, u_next):
          full = shift_t00(u_next, t00_c)
          out = f(shift_t00(u, t00_c), full)
          return jax.tree_util.tree_map(lambda c, o, a: c + (o - a), u_next, out, full)
        return g
      filters = filters + [f.with_t00(t00_c) if hasattr(f, 'with_t00') else _unshifted(f) for f in extra_filters]
    else:
      filters = filters + list(extra_filters)
  step_fn = dinosaur.time_integration.step_with_filters(step_fn, filters)
  advance_chunk = jax.jit(
      dinosaur.time_integration.trajectory_from_step(
          step_fn, outer_steps=outer_steps_per_chunk, inner_steps=inner_steps
      )
  )

  print(f'Running on device(s): {jax.devices()}')
  overall_start = time.time()
  for chunk_index in range(start_chunk, n_chunks):
    chunk_start = time.time()
    state, trajectory = jax.block_until_ready(advance_chunk(state))
    chunk_elapsed = time.time() - chunk_start

    day_offset = chunk_index * checkpoint_every_days
    times_days = day_offset + save_every_days * np.arange(
        1, outer_steps_per_chunk + 1
    )
    ds = trajectory_to_xarray(
        coords,
        physics_specs,
        jax.device_get(shift_t00(trajectory, t00_c) if t00_offset else trajectory),
        times_days * units.day,
        ref_temps,
    )
    chunk_path = os.path.join(output_dir, f'{exp_name}_chunk_{chunk_index:04d}.nc')
    ds.to_netcdf(chunk_path)

    meta = dict(config)
    meta['chunks_completed'] = chunk_index + 1
    save_checkpoint(checkpoint_path, shift_t00(state, t00_c) if t00_offset else state, meta)

    if not _all_finite(state):
      raise FloatingPointError(
          f'Non-finite value(s) detected in model state after chunk '
          f'{chunk_index + 1}/{n_chunks} '
          f'({(chunk_index + 1) * checkpoint_every_days:.0f}/'
          f'{total_time_days:.0f} days). Stopping early rather than '
          f'continuing to burn compute on a NaN-contaminated run -- this '
          f"chunk's diagnostics ({chunk_path}) and checkpoint were still "
          f'written to disk for inspection before raising.'
      )

    total_elapsed = time.time() - overall_start
    chunks_done_this_run = chunk_index + 1 - start_chunk
    chunks_left = n_chunks - chunk_index - 1
    eta_seconds = (
        total_elapsed / chunks_done_this_run * chunks_left
        if chunks_done_this_run
        else float('nan')
    )
    print(
        f'chunk {chunk_index + 1}/{n_chunks} '
        f'({(chunk_index + 1) * checkpoint_every_days:.0f}/'
        f'{total_time_days:.0f} days) done in {chunk_elapsed:.1f}s, '
        f'wrote {chunk_path}; ETA {eta_seconds / 60:.1f} min',
        flush=True,
    )

  print(f'Finished all {n_chunks} chunks in {time.time() - overall_start:.1f}s.')
  return state


def _all_finite(pytree) -> bool:
  """True iff every leaf of `pytree` (e.g. a raw model `State`) is finite."""
  leaves = jax.tree_util.tree_leaves(pytree)
  return all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves)


def load_chunked_output(output_dir: str, exp_name: str) -> xarray.Dataset:
  """Loads and concatenates all chunk files written by `run_integration_chunked`."""
  pattern = os.path.join(output_dir, f'{exp_name}_chunk_*.nc')
  paths = sorted(glob.glob(pattern))
  if not paths:
    raise FileNotFoundError(f'No chunk files found matching {pattern}')
  return xarray.open_mfdataset(paths, combine='by_coords')
