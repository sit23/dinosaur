"""A physics-only ("column model") version of the grey-radiation Jupiter GCM.

Isca has a literal single-column mode (`ColumnCodeBase`) that runs physics
with no horizontal dynamics at all -- Stephen used it (see
`/home/links/sit204/project_specific_codes/jupiter_heat_flux/check_column_hf.py`
and the `small_giant_planet_column_40_levels_3_bar_4.5_sh_lw_int_flux_del_int_flux_*`
datasets in `isca_data_intel`) to isolate radiation + dry convection + vertical
diffusion from dycore effects, and to check the column's TOA radiative
imbalance against the prescribed internal heat flux directly, without eddies
or mean-flow adjustment confounding the comparison.

This module is dinosaur's equivalent. Rather than degenerating the full
spectral `PrimitiveEquations`/`CoordinateSystem` machinery down to a
zero-dynamics case (which would still pay for spherical-harmonic transforms
it doesn't need), it calls the *same* underlying physics functions used by
the full 3D `grey_radiation` GCM (`grey_radiation.py`, `dry_convection.py`,
and the new `vertical_diffusion.py`) directly on a plain `[levels, latitude]`
array -- no spectral transforms, no `State`/`temperature_variation` split
(this module tracks absolute temperature throughout, since there's no
spectral reference-profile decomposition to maintain).

Physics config matches the full 3D `grey_radiation` Jupiter runs exactly
(T85's grid only used here to source a Gaussian latitude array; nothing
spectral is otherwise touched): 3 bar / 40 levels / `scale_heights=4.5`,
reduced-radius ("small Jupiter") constants, `internal_flux_method=
'upward_lw_bc'`, `integration_method='pade'`, `dry_convection` `tau=21600s`/
`gamma=1.0` -- see `run_grey_radiation_t85_1000day.py`'s header comment for
where these were traced back to Isca's actual poster-run `input.nml`. The new
`vertical_diffusion` term matches the *column-model* reference run's own
namelist exactly (`rich_crit_diff=3.0`, `young_read_timescale=21600.0`,
`rich_prandtl=0.0` -- i.e. `u = v = 0` throughout, since a column model has
no dynamically-generated wind shear; see `vertical_diffusion.py`'s module
docstring for why this is Isca's own deliberate column-model choice too, not
a simplification specific to this port).

Numerics: radiation and convection are combined via a single explicit-Euler
step (matching how `time_integration.compose_equations` sums `ExplicitODE`
terms in the full 3D GCM); vertical diffusion is then applied as an implicit
backward-Euler correction on top (`vertical_diffusion.diffuse_temperature`),
operator-split rather than folded into one joint implicit solve the way
Isca's `gcm_vert_diff_down`/`_up` do. This is a deliberate simplification (see
`vertical_diffusion.py`'s module docstring for why folding it in isn't
currently possible within dinosaur's `ImplicitExplicitODE` framework anyway)
-- acceptable here because vertical diffusion is a small correction on top of
radiative-convective relaxation, not the dominant term.
"""

import os
import time
from typing import NamedTuple

from dinosaur import coordinate_systems
from dinosaur import dry_convection
from dinosaur import grey_radiation
from dinosaur import primitive_equations
from dinosaur import scales
from dinosaur import sigma_coordinates
from dinosaur import spherical_harmonic
from dinosaur import units as units_lib
from dinosaur import vertical_diffusion

import jax
import jax.numpy as jnp
import numpy as np

units = scales.units


class ColumnDiagnostics(NamedTuple):
  temperature: jnp.ndarray  # [n_save, levels, lat]
  olr: jnp.ndarray  # [n_save, lat]
  swdn_toa: jnp.ndarray  # [n_save, lat]
  dT_rad: jnp.ndarray  # [n_save, levels, lat]
  dT_conv: jnp.ndarray  # [n_save, levels, lat]


def latitudes_from_grid(max_wavenumber: int, gaussian_nodes: int) -> np.ndarray:
  """Gaussian latitudes (radians) from a spherical-harmonic grid, no transforms used."""
  horizontal = spherical_harmonic.Grid.construct(
      max_wavenumber=max_wavenumber, gaussian_nodes=gaussian_nodes
  )
  _, sin_lat = horizontal.nodal_mesh  # shape [lon, lat]; constant along lon.
  return np.arcsin(sin_lat[0, :])


def run_column_model(
    physics_specs: units_lib.SimUnitsProtocol,
    lat: np.ndarray,
    layers: int,
    scale_heights: float,
    p0: units_lib.Quantity,
    flux_heat_gp: units_lib.Quantity,
    delta_int_flux: units_lib.Quantity,
    dt_si: units_lib.Quantity,
    total_time_si: units_lib.Quantity,
    save_every_si: units_lib.Quantity,
    initial_temperature_si: units_lib.Quantity = 170.0 * units.degK,
    integration_method: str = 'pade',
    dry_convection_tau_si: units_lib.Quantity = 21600.0 * units.s,
    dry_convection_gamma: float = 1.0,
    vert_diff_rich_crit: float = 3.0,
    vert_diff_tau_si: units_lib.Quantity = 21600.0 * units.s,
    include_vertical_diffusion: bool = True,
    include_convection: bool = True,
    sw_tau_0: float = 3.0,
    vertical_override: sigma_coordinates.SigmaCoordinates | None = None,
    initial_temperature_field_nd: jnp.ndarray | None = None,
    tau_reference_pressure: units_lib.Quantity | None = None,
) -> tuple[jnp.ndarray, ColumnDiagnostics]:
  """Integrates the grey-radiation column model (radiation + convection + vertical diffusion).

  Args:
    physics_specs: physical constants (use `PrimitiveEquationsSpecs.from_si`
      with the same reduced-radius/omega/gravity/scale as the full 3D
      `grey_radiation` runs, for a direct comparison).
    lat: latitudes (radians), shape `[n_lat]` -- one independent column per
      latitude, no longitude dependence (all of the physics here is zonally
      symmetric).
    layers, scale_heights, p0: vertical grid, matching
      `sigma_coordinates.SigmaCoordinates.equidistant_log`.
    flux_heat_gp, delta_int_flux: passed to
      `grey_radiation.legendre_p2_internal_flux`.
    dt_si: physics timestep.
    total_time_si: total integration time.
    save_every_si: trajectory save interval.
    initial_temperature_si: uniform isothermal initial condition.
    integration_method, dry_convection_tau_si, dry_convection_gamma,
      vert_diff_rich_crit, vert_diff_tau_si: physics parameters, see
      `grey_radiation.GiantPlanetGreyRadiation`, `dry_convection.
      DryConvectiveAdjustment`, and `vertical_diffusion.diffuse_temperature`.
    include_vertical_diffusion: if `False`, skip the vertical-diffusion
      correction entirely (the step becomes pure explicit radiation +
      convection) -- for an ablation comparing against the `True` (default)
      case and against Isca's own column-model reference run, to isolate
      how much of any radiation+convection-vs-Isca gap is actually
      attributable to the missing diffusion term specifically.
    include_convection: if `False`, skip `dry_convection.adjustment_tendency`
      entirely -- for a pure-radiation-only column (no convection, and pair
      with `include_vertical_diffusion=False` for no diffusion either),
      isolating `GiantPlanetGreyRadiation` alone across the full latitude
      array. `True` (default) reproduces every existing call site's
      behavior exactly (convection was previously unconditional).
    sw_tau_0: shortwave reference optical depth (`GiantPlanetGreyRadiation`'s
      own default is `3.0`, reproduced here). `0.0` disables all atmospheric
      SW absorption -- every level's `sw_tau=0`, so `sw_down` is unattenuated
      with depth and the full insolation reaches the surface boundary
      condition unabsorbed, for isolating whether SW absorption specifically
      (as opposed to the internal-flux boundary term) drives a comparison
      discrepancy.
    vertical_override: if given, use this `SigmaCoordinates` directly instead
      of constructing one via `equidistant_log(layers, scale_heights)` --
      for testing an alternative grid-construction formula (e.g. matching
      Isca's exact `compute_uneven_sigma` convention) without touching the
      shared `equidistant_log` classmethod used throughout the rest of the
      project. `layers`/`scale_heights` are ignored when this is given.
    initial_temperature_field_nd: if given, `[layers, n_lat]` nondimensional
      temperature to warm-start from instead of `initial_temperature_si`'s
      uniform isothermal profile -- for continuing an already-converged run
      at a different `dt_si` to check for timestep-sensitivity drift, much
      cheaper than a fresh equilibration from isothermal at the smaller dt.
    tau_reference_pressure: if given, use this (instead of `p0`) as the
      reference pressure in the LW/SW optical-depth formulas
      (`tau = tau_0*(p/reference)^exponent`). Both codebases hardcode this
      reference at 3e5 Pa *independent* of the column's own surface
      pressure (Isca's Fortran literally writes `/3.e5` regardless of
      `reference_sea_level_press`) -- for a shallower-domain test (`p0`
      less than 3e5 Pa, truncating before the deep layers), this needs to
      be set explicitly to `3e5 * units.pascal` to match that hardcoded
      behavior and keep the optical-depth-vs-pressure relationship
      identical to the full-depth case, rather than confoundingly
      rescaling it to the new, shallower `p0`. Defaults to `p0` (matching
      every existing call site's behavior, where `p0` was always 3e5 Pa
      anyway so this was never distinguishable before).

  Returns:
    `(final_temperature, diagnostics)`: `final_temperature` has shape
    `[layers, n_lat]`; `diagnostics` holds saved trajectories with a leading
    `n_save` axis.
  """
  if vertical_override is not None:
    vertical = vertical_override
    layers = vertical.layers
  else:
    vertical = sigma_coordinates.SigmaCoordinates.equidistant_log(
        layers, scale_heights
    )
  sigma = vertical.centers[:, np.newaxis]
  boundaries = vertical.boundaries[:, np.newaxis]

  p0_nd = physics_specs.nondimensionalize(p0)
  p_half = boundaries * p0_nd  # [layers + 1, n_lat], constant in time (no dynamics).
  p_full = sigma * p0_nd
  tau_ref_nd = (
      physics_specs.nondimensionalize(tau_reference_pressure)
      if tau_reference_pressure is not None
      else p0_nd
  )

  g = physics_specs.g
  cp = physics_specs.Cp
  kappa = physics_specs.kappa
  R = physics_specs.R
  stefan_boltzmann = physics_specs.nondimensionalize(scales.STEFAN_BOLTZMANN)

  # Radiation parameters below reproduce `GiantPlanetGreyRadiation`'s own
  # `__init__` defaults directly (rather than instantiating that class, which
  # is coupled to a spectral `State`/`CoordinateSystem` we don't want here)
  # -- the same values the full 3D `grey_radiation` runs use, since none of
  # those driver scripts override them either (see
  # `run_grey_radiation_t85_1000day.py`). `sw_tau_0` is a function parameter
  # (default 3.0, matching that same reproduced default) rather than hardcoded
  # here, so callers can zero out SW absorption for a diagnostic.
  sw_tau_exponent = 1.0
  lw_tau_0 = 80.0
  lw_tau_exponent = 2.0
  single_scattering_albedo = 0.8
  back_scatter = 0.398
  surface_albedo = 0.0
  solar_constant = 50.7 * units.W / units.m**2

  g_asym = 1 - 2 * back_scatter
  sqrt_scat = np.sqrt(1 - g_asym * single_scattering_albedo)
  sqrt_abs = np.sqrt(1 - single_scattering_albedo)
  scattering_albedo = (sqrt_scat - sqrt_abs) / (sqrt_scat + sqrt_abs)
  ga_asym = 2 * sqrt_abs * sqrt_scat

  solar_constant_nd = physics_specs.nondimensionalize(solar_constant)
  insolation = (solar_constant_nd / np.pi) * np.cos(lat)  # [n_lat], matches
  # `lw_down[-1]`/`sw_down[-1]`'s shape below -- no leading singleton axis.

  flux_profile = grey_radiation.legendre_p2_internal_flux(
      flux_heat_gp, delta_int_flux
  )
  flux_heat_gp_nd = physics_specs.nondimensionalize(flux_profile(lat))  # [n_lat]

  dt = physics_specs.nondimensionalize(dt_si)
  total_time = physics_specs.nondimensionalize(total_time_si)
  save_every = physics_specs.nondimensionalize(save_every_si)
  n_steps = int(round(total_time / dt))
  save_every_steps = max(1, int(round(save_every / dt)))

  dry_conv_tau = physics_specs.nondimensionalize(dry_convection_tau_si)
  vert_diff_tau = physics_specs.nondimensionalize(vert_diff_tau_si)
  vert_diff_small = physics_specs.nondimensionalize(
      vertical_diffusion._SMALL * units.m**2 / units.s**2)

  if initial_temperature_field_nd is not None:
    temperature_init = initial_temperature_field_nd
  else:
    T0 = physics_specs.nondimensionalize(initial_temperature_si)
    temperature_init = jnp.full((layers, lat.shape[0]), T0)
  u_zero = jnp.zeros_like(temperature_init)

  def radiative_convective_tendency(temperature):
    sw_down = grey_radiation.shortwave_down_flux(
        p_half, insolation, sw_tau_0, sw_tau_exponent, tau_ref_nd,
        scattering_albedo, ga_asym,
    )
    tau_lw = grey_radiation.longwave_tau(
        p_half, lw_tau_0, lw_tau_exponent, tau_ref_nd
    )
    dtrans = grey_radiation.longwave_dtrans(tau_lw, method=integration_method)
    blackbody = stefan_boltzmann * temperature**4
    lw_down, lw_up = grey_radiation.longwave_fluxes(
        blackbody, dtrans, sw_down[-1], surface_albedo,
        internal_flux=flux_heat_gp_nd,
    )
    rad_flux = (lw_up - lw_down) + (0.0 - sw_down)
    dT_rad = grey_radiation.radiative_heating_rate(rad_flux, p_half, g, cp)

    if not include_convection:
      dT_conv = jnp.zeros_like(dT_rad)
    else:
      dp_half = p_half[1:] - p_half[:-1]
      tp = dry_convection.parcel_temperature(
          temperature, p_full, dry_convection_gamma, kappa
      )
      dT_conv = dry_convection.adjustment_tendency(
          temperature, tp, dp_half, dry_conv_tau
      )
    olr = lw_up[0]
    swdn_toa = sw_down[0]
    return dT_rad, dT_conv, olr, swdn_toa

  def step(temperature, _):
    dT_rad, dT_conv, olr, swdn_toa = radiative_convective_tendency(temperature)
    t_explicit = temperature + dt * (dT_rad + dT_conv)
    if include_vertical_diffusion:
      # `get_geopotential_on_sigma` is written for `[levels, lat, lon]`
      # arrays (its dense matvec's einsum pattern requires 3 trailing
      # dims); add and drop a size-1 lon axis around this one call.
      z_full = primitive_equations.get_geopotential_on_sigma(
          temperature[..., jnp.newaxis],
          nodal_orography=jnp.zeros_like(temperature[0, ..., jnp.newaxis]),
          sigma=vertical,
          gravity_acceleration=g,
          ideal_gas_constant=R,
      )[..., 0] / g
      t_new = vertical_diffusion.diffuse_temperature(
          t_explicit, u_zero, u_zero, z_full, p_half, R, g, cp, dt,
          rich_crit_diff=vert_diff_rich_crit, tau=vert_diff_tau,
          small=vert_diff_small,
      )
    else:
      t_new = t_explicit
    diag = (t_new, olr, swdn_toa, dT_rad, dT_conv)
    return t_new, diag

  def chunk(temperature, _):
    temperature, diags = jax.lax.scan(
        step, temperature, xs=None, length=save_every_steps
    )
    last = jax.tree_util.tree_map(lambda x: x[-1], diags)
    return temperature, last

  n_chunks = max(1, n_steps // save_every_steps)
  final_temperature, saved = jax.lax.scan(
      chunk, temperature_init, xs=None, length=n_chunks
  )
  t_traj, olr_traj, swdn_traj, dT_rad_traj, dT_conv_traj = saved
  diagnostics = ColumnDiagnostics(
      temperature=t_traj,
      olr=olr_traj,
      swdn_toa=swdn_traj,
      dT_rad=dT_rad_traj,
      dT_conv=dT_conv_traj,
  )
  return final_temperature, diagnostics


def radiative_tendency_once(
    physics_specs: units_lib.SimUnitsProtocol,
    lat: np.ndarray,
    layers: int,
    scale_heights: float,
    p0: units_lib.Quantity,
    flux_heat_gp: units_lib.Quantity,
    delta_int_flux: units_lib.Quantity,
    temperature_si: units_lib.Quantity,
    integration_method: str = 'pade',
) -> jnp.ndarray:
  """Evaluates `dT_rad` once on a given temperature profile -- no timestepping.

  For comparing the *instantaneous* radiative tendency against Isca's own
  `tdt_rad`+`tdt_solar` diagnostics (both evaluated on the identical input
  profile, before either model's time-integration scheme has moved the
  state at all) -- isolates the formula itself from any confound due to the
  differing time-integration schemes (explicit Euler/JAX here vs. Isca's
  leapfrog/Robert-Asselin filter), which `run_column_model`'s full
  trajectory comparison cannot do on its own.

  Duplicates the same radiation setup as `run_column_model` (same
  hardcoded `GiantPlanetGreyRadiation.__init__` defaults, see that
  function's own comment for why) -- deliberately, rather than factoring
  out a shared helper, since `run_column_model`'s tendency closure also
  captures `include_convection`/diffusion-specific state this function
  doesn't need.

  Args:
    physics_specs, lat, layers, scale_heights, p0, flux_heat_gp,
      delta_int_flux, integration_method: see `run_column_model`.
    temperature_si: `[layers, n_lat]` (or broadcastable), the profile to
      evaluate the tendency at.

  Returns:
    `dT_rad`, nondimensional (rate, not an SI quantity -- dimensionalize
    with `physics_specs.dimensionalize(dT_rad, units.degK / units.day)`
    or similar as needed by the caller).
  """
  vertical = sigma_coordinates.SigmaCoordinates.equidistant_log(
      layers, scale_heights
  )
  sigma = vertical.centers[:, np.newaxis]
  boundaries = vertical.boundaries[:, np.newaxis]

  p0_nd = physics_specs.nondimensionalize(p0)
  p_half = boundaries * p0_nd

  g = physics_specs.g
  cp = physics_specs.Cp
  stefan_boltzmann = physics_specs.nondimensionalize(scales.STEFAN_BOLTZMANN)

  sw_tau_0 = 3.0
  sw_tau_exponent = 1.0
  lw_tau_0 = 80.0
  lw_tau_exponent = 2.0
  single_scattering_albedo = 0.8
  back_scatter = 0.398
  surface_albedo = 0.0
  solar_constant = 50.7 * units.W / units.m**2

  g_asym = 1 - 2 * back_scatter
  sqrt_scat = np.sqrt(1 - g_asym * single_scattering_albedo)
  sqrt_abs = np.sqrt(1 - single_scattering_albedo)
  scattering_albedo = (sqrt_scat - sqrt_abs) / (sqrt_scat + sqrt_abs)
  ga_asym = 2 * sqrt_abs * sqrt_scat

  solar_constant_nd = physics_specs.nondimensionalize(solar_constant)
  insolation = (solar_constant_nd / np.pi) * np.cos(lat)

  flux_profile = grey_radiation.legendre_p2_internal_flux(
      flux_heat_gp, delta_int_flux
  )
  flux_heat_gp_nd = physics_specs.nondimensionalize(flux_profile(lat))

  temperature = physics_specs.nondimensionalize(temperature_si)
  temperature = jnp.broadcast_to(temperature, (layers, lat.shape[0]))

  sw_down = grey_radiation.shortwave_down_flux(
      p_half, insolation, sw_tau_0, sw_tau_exponent, p0_nd,
      scattering_albedo, ga_asym,
  )
  tau_lw = grey_radiation.longwave_tau(
      p_half, lw_tau_0, lw_tau_exponent, p0_nd
  )
  dtrans = grey_radiation.longwave_dtrans(tau_lw, method=integration_method)
  blackbody = stefan_boltzmann * temperature**4
  lw_down, lw_up = grey_radiation.longwave_fluxes(
      blackbody, dtrans, sw_down[-1], surface_albedo,
      internal_flux=flux_heat_gp_nd,
  )
  rad_flux = (lw_up - lw_down) + (0.0 - sw_down)
  dT_rad = grey_radiation.radiative_heating_rate(rad_flux, p_half, g, cp)
  return dT_rad


ANALYSIS_DATA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'analysis_data'
)


def run_or_load_column_model(cache_name: str, **kwargs) -> tuple[jnp.ndarray, ColumnDiagnostics]:
  """Runs `run_column_model`, or loads a cached result if present.

  These integrations take on the order of an hour each even at a validated
  -large timestep; caching the full saved trajectory (all latitudes and
  diagnostics, not just the final state) to disk means a later question
  that only needs a different latitude slice or a different diagnostic
  doesn't require re-running the whole integration -- load the cache, then
  slice/re-plot as needed.

  Deliberately shared between the standalone driver script
  (`run_column_model_del_flux_0.0.py`, which does the actual expensive
  integration as its own `python` process -- not inside a notebook cell,
  see that script's docstring for why) and `column_model_results_log
  .ipynb` (which only ever loads from this cache, never runs the model
  itself) -- both call this exact function, so there's one cache format
  and one place that decides whether to (re)compute.

  Args:
    cache_name: cache file stem (no extension); saved/loaded at
      `ANALYSIS_DATA_DIR/{cache_name}.npz`.
    **kwargs: forwarded to `run_column_model` if a fresh run is needed.

  Returns:
    `(final_temperature, diagnostics)`, matching `run_column_model`, except
    `final_temperature` and `diagnostics`' fields are plain `np.ndarray`s
    when loaded from cache (not `jnp.ndarray`s) -- callers that need a JAX
    array should wrap with `jnp.asarray` explicitly.
  """
  os.makedirs(ANALYSIS_DATA_DIR, exist_ok=True)
  cache_path = os.path.join(ANALYSIS_DATA_DIR, f'{cache_name}.npz')
  if os.path.exists(cache_path):
    d = np.load(cache_path)
    diagnostics = ColumnDiagnostics(
        temperature=d['temperature'], olr=d['olr'], swdn_toa=d['swdn_toa'],
        dT_rad=d['dT_rad'], dT_conv=d['dT_conv'],
    )
    print(f'loaded cached result from {cache_path}', flush=True)
    return d['final_temperature'], diagnostics

  t0 = time.time()
  final_temperature, diagnostics = run_column_model(**kwargs)
  final_temperature.block_until_ready()
  print(f'ran fresh in {time.time() - t0:.1f}s, caching to {cache_path}', flush=True)
  np.savez(
      cache_path,
      final_temperature=np.array(final_temperature),
      temperature=np.array(diagnostics.temperature),
      olr=np.array(diagnostics.olr),
      swdn_toa=np.array(diagnostics.swdn_toa),
      dT_rad=np.array(diagnostics.dT_rad),
      dT_conv=np.array(diagnostics.dT_conv),
  )
  return final_temperature, diagnostics
