# Copyright 2023 Google LLC

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     https://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Vertical (turbulent) diffusion, for use alongside `grey_radiation`.

Ports the "Young & Read" free-atmosphere diffusivity scheme used by Isca's
`diffusivity_mod`/`vert_diff_mod`, as configured for the giant-planet column
model (`exp/moist_giant_planet/column_version/mk4/int_flux_sweep/lw_int_flux/
shallow_sweep_small_planet_dynamics_lower_diss.py` on branch `moist_giant_23`)
that produced the reference `del_flux` dataset this project compares against.

That configuration is notably *not* Isca's default Earth-like "simple"
boundary-layer scheme (`diffusivity_nml: do_simple=False`). A giant planet has
no real surface, so `vert_turb_driver_nml: do_pbl_diff=.false.` disables the
whole friction-velocity/PBL-depth machinery (`pbl_depth`, `diffusivity_pbl`)
entirely -- `h` (PBL depth) is fixed at exactly 0, so mixing is active at
every level, not just above a computed boundary layer. Only the free-
atmosphere branch (`diffusivity_free`, `free_atm_diff=.true.`) contributes,
and within it `young_read_jupiter_diffusivity=.true.` selects a variant that
does *not* depend on friction velocity/buoyancy scale at all:

  Ri = max(0, b * dz / (du**2 + dv**2))   where `b = g * ds / s`, `du`/`dv`
       the wind difference and `ds`/`s` the difference/value of the
       dry-static-energy-like quantity `T + (g/cp) z` (not raw T -- see
       `_static_energy_over_cp`), all finite-differenced across each interior
       half-level
  fri = (1 - Ri / Ri_crit)**3, or 1.0 wherever the un-floored `b * dz /
        (du**2+dv**2)` was <= 0 (unstable stratification -- full mixing)
  K_t = fri * dz**2 / (3 * tau),   where mixing is applied only if Ri < Ri_crit
  K_m = K_t * rich_prandtl

The reference config's `rich_prandtl=0.0` -- so **momentum is not diffused by
this scheme at all**, only temperature. Isca's own comment on this namelist
block ("rich_prandtl=0. # Just a column option -- make this 1 when dycore
turned on") confirms this is a deliberate column-model choice: `rich_prandtl`
would normally set K_m so that the *shear* term in `Ri` reflects real,
dynamically-generated wind shear, but in a column model with no dynamics
`u = v = 0` identically, so shear-driven mixing has nothing to act on and
`K_m` is set to zero rather than being spuriously nonzero. This module
therefore only implements temperature diffusion; see the module docstring of
`jupiter_column_model.py` for how it's driven alongside `grey_radiation` and
`dry_convection` with `u = v = 0`.

`Ri_crit=3.0` and `tau` (`young_read_timescale`, default 21600s -- the same 6h
value as `dry_convection`'s default relaxation timescale) match the reference
namelist exactly.

The lower boundary condition matches Isca's implicit solve (`vert_diff_mod`)
for the `gp_surface=.true., mixed_layer_bc=.false.` case: since there's no
real surface to exchange heat with, Isca's `tq_vert_diff`/`diff_surface`
surface-coupling terms (`dsens_datmos`, `sens`) reduce to a no-op, equivalent
to a simple zero-flux (insulating) boundary at the bottom of the column --
matching the *top* boundary, which is always zero-flux. All of the giant
planet's interior heat enters through `grey_radiation`'s boundary condition
(`internal_flux_method='upward_lw_bc'`), not through this scheme; a nonzero
diffusive surface flux here would double-count it.

The implicit (backward Euler) tridiagonal solve for the diffusion equation
itself follows Isca's `vert_diff_mod` (`compute_mu`, `compute_nu`,
`compute_e`, `compute_f`, `explicit_tend`) -- a standard flux-form
finite-volume discretization in pressure coordinates, solved via the Thomas
algorithm. It is implemented directly against a fixed `dt` (the model's
physics timestep) rather than as a generic `dinosaur.time_integration`
`ExplicitODE`/`ImplicitExplicitODE` term: `compose_equations` only supports a
single `ImplicitExplicitODE` per model (already used by `PrimitiveEquations`
for gravity waves), so a second implicit term can't currently be composed
into the full spectral GCM this way.

`make_step_filter` wires this into the full 3D spectral GCM anyway, using
the *other* extension point already used for spectral damping
(`time_integration.step_with_filters`/`runge_kutta_step_filter`): a
"filter" is just a `state -> state` function applied after each full RK
step, exactly the same shape as an operator-split implicit correction. It
uses the dycore's *real* (`vor_div_to_uv_nodal`) wind shear for the
Richardson number, rather than `u=v=0` as the column model does, since
real shear is exactly what's available (and physically present) once the
dycore is on.

**Known, currently-unresolved gap**: `make_step_filter` still only
diffuses temperature, not momentum (matching the column model). This
was correct for one Isca dynamics-enabled sibling script
(`shallow_sweep_small_planet_dynamics_lower_diss.py`, `delta_int_flux=
-8.0` only, `rich_prandtl=0.0`) -- but reading the *actual* script that
produced the `del_flux=0.0`/`4.0` reference dataset this project mainly
compares against (`shallow_sweep_small_planet_dynamics_2.py`,
`small_giant_planet_t85_low_diss_consv_energy_del_flux_*`) shows it uses
`rich_prandtl=1.0` instead -- i.e. that reference run *does* diffuse
momentum, with `K_m = K_t` exactly (Prandtl number 1). Properly matching
it would mean also vertically diffusing `u`/`v` (nodal) and converting the
result back to a `vorticity`/`divergence` tendency -- not yet implemented
here. Until it is, any comparison using `make_step_filter` in the full 3D
model is a genuine but *incomplete* test of the diffusion hypothesis
(temperature-mixing only) -- flag this explicitly in any write-up, don't
present it as a full replication of Isca's del_flux=0.0 reference physics.
"""

import dataclasses

from dinosaur import coordinate_systems
from dinosaur import grey_radiation
from dinosaur import primitive_equations
from dinosaur import scales
from dinosaur import spherical_harmonic
from dinosaur import time_integration
from dinosaur import typing
from dinosaur import units as units_lib

import jax
import jax.numpy as jnp
import numpy as np

Quantity = typing.Quantity
Array = typing.Array

# pylint: disable=invalid-name

_SMALL = 1e-4  # Isca's `small`, in `diffusivity_free`'s Richardson-number floor.


def _static_energy_over_cp(
    temperature: jnp.ndarray, z_full: jnp.ndarray, gcp: float
) -> jnp.ndarray:
  """`T + (g/cp) z`, Isca's `svcp` (dry case, no virtual-temperature term)."""
  return temperature + gcp * z_full


def young_read_diffusivity(
    temperature: jnp.ndarray,
    u: jnp.ndarray,
    v: jnp.ndarray,
    z_full: jnp.ndarray,
    gravity_acceleration: float,
    cp: float,
    rich_crit_diff: float = 3.0,
    tau: float = 21600.0,
    small: float = _SMALL,
) -> jnp.ndarray:
  """Temperature diffusivity `K_t` at interior half-levels.

  Args:
    temperature: temperature at layer centers, shape `[n, ...]`, index 0 at
      the top of the domain and index `n - 1` at the bottom (matching
      `dry_convection.parcel_temperature`'s convention).
    u, v: horizontal wind components at layer centers, same shape as
      `temperature`. Pass zeros for a column model with no dynamics (see
      module docstring) -- shear-driven mixing then only activates through
      the unstable-stratification (`fri = 1`) branch.
    z_full: geopotential height (`geopotential / g`) at layer centers, same
      shape as `temperature`.
    gravity_acceleration: `g`.
    cp: isobaric heat capacity.
    rich_crit_diff: critical Richardson number above which mixing is zero.
    tau: fixed overturning timescale (Isca's `young_read_timescale`).
    small: floor added to the squared wind shear in the Richardson number,
      in the same units as `u**2`. The default is Isca's 1e-4 m^2 s^-2, which
      is only right for SI inputs; nondimensional callers must pass
      `physics_specs.nondimensionalize(1e-4 * m**2 / s**2)`. (Passing the SI
      value with nondimensional winds made the floor dominate the shear and
      forced Ri ~ 0.2 everywhere, i.e. full mixing even in stable layers.)

  Returns:
    `K_t`, shape `[n - 1, ...]`: one value per interior half-level (i.e. per
    interface between adjacent layers `k` and `k + 1`); there is no value for
    the top or bottom boundary of the domain, which are always zero-flux
    (insulating) -- see module docstring.
  """
  gcp = gravity_acceleration / cp
  svcp = _static_energy_over_cp(temperature, z_full, gcp)
  dz = z_full[:-1] - z_full[1:]
  b = gravity_acceleration * (svcp[:-1] - svcp[1:]) / svcp[1:]
  speed2 = (u[:-1] - u[1:]) ** 2 + (v[:-1] - v[1:]) ** 2
  rich_raw = b * dz / (speed2 + small)
  rich = jnp.maximum(rich_raw, 0.0)
  fri = jnp.where(rich_raw <= 0, 1.0, (1.0 - rich / rich_crit_diff) ** 3)
  k_t = jnp.where(rich < rich_crit_diff, fri * dz**2 / (3 * tau), 0.0)
  return k_t


def _thomas_solve(
    sub: jnp.ndarray, diag: jnp.ndarray, sup: jnp.ndarray, rhs: jnp.ndarray
) -> jnp.ndarray:
  """Solves a tridiagonal system along axis 0 via the Thomas algorithm.

  Args:
    sub: sub-diagonal `a[k] = A[k, k-1]`, shape `[n, ...]`; `sub[0]` is
      ignored (there is no `k=-1`).
    diag: main diagonal `b[k] = A[k, k]`, shape `[n, ...]`.
    sup: super-diagonal `c[k] = A[k, k+1]`, shape `[n, ...]`; `sup[-1]` is
      ignored.
    rhs: right-hand side `d[k]`, shape `[n, ...]`.

  Returns:
    The solution `x`, shape `[n, ...]`.
  """
  def fwd(c_prev, abc):
    a_k, b_k, c_k = abc
    denom = b_k - a_k * c_prev
    c_new = c_k / denom
    return c_new, (c_new, denom)
  _, (c_prime, denom) = jax.lax.scan(
      fwd, jnp.zeros_like(diag[0]), (sub, diag, sup)
  )

  def fwd_d(d_prev, a_d_denom):
    a_k, d_k, denom_k = a_d_denom
    d_new = (d_k - a_k * d_prev) / denom_k
    return d_new, d_new
  _, d_prime = jax.lax.scan(
      fwd_d, jnp.zeros_like(rhs[0]), (sub, rhs, denom)
  )

  x_last = d_prime[-1]
  x_rest = grey_radiation._affine_scan(
      -c_prime[:-1], d_prime[:-1], x_last, reverse=True
  )
  return jnp.concatenate([x_rest, x_last[jnp.newaxis]], axis=0)


def diffuse_temperature(
    temperature: jnp.ndarray,
    u: jnp.ndarray,
    v: jnp.ndarray,
    z_full: jnp.ndarray,
    p_half: jnp.ndarray,
    ideal_gas_constant: float,
    gravity_acceleration: float,
    cp: float,
    dt: float,
    rich_crit_diff: float = 3.0,
    tau: float = 21600.0,
    small: float = _SMALL,
) -> jnp.ndarray:
  """Combines `young_read_diffusivity` with an implicit diffusion step.

  Args:
    temperature: temperature at layer centers, shape `[n, ...]`.
    u, v: horizontal wind at layer centers, same shape (pass zeros for a
      column model -- see module docstring).
    z_full: geopotential height at layer centers, same shape.
    p_half: pressure at half-levels, shape `[n + 1, ...]`.
    ideal_gas_constant: `R`.
    gravity_acceleration: `g`.
    cp: isobaric heat capacity.
    dt: timestep over which to apply the implicit diffusion.
    rich_crit_diff: critical Richardson number, see `young_read_diffusivity`.
    tau: fixed overturning timescale, see `young_read_diffusivity`.

  Returns:
    Updated temperature, same shape as `temperature`.
  """
  k_t = young_read_diffusivity(
      temperature, u, v, z_full, gravity_acceleration, cp,
      rich_crit_diff=rich_crit_diff, tau=tau, small=small,
  )
  # Diffuse the dry-static-energy-like quantity `T + (g/cp) z`, not raw T --
  # matching Isca's `tq_vert_diff` (`tt = t + z_full*gcp`, diffused in place
  # of `t`). `z_full` is a fixed background field here (not itself evolved
  # by this step), so its tendency is zero and this is just a change of
  # variable for the flux/gradient calculation, not an extra physical term:
  # subtracting it back out after solving recovers the temperature tendency.
  # The distinction matters physically -- diffusing raw T relaxes the
  # column toward *isothermal* (T uniform is the "well-mixed" state for
  # raw T), which is wrong for a compressible atmosphere under gravity;
  # diffusing static energy relaxes it toward the *dry adiabat* instead,
  # the actually-correct neutrally-mixed state. An earlier version of this
  # function diffused raw T directly and produced an unphysical, nearly
  # isothermal deep atmosphere in the column-model comparison
  # (`column_model_results_log.ipynb`) that Isca's own reference run (which
  # correctly diffuses static energy) did not show.
  return temperature + diffuse_temperature_increment(
      temperature, u, v, z_full, p_half, ideal_gas_constant,
      gravity_acceleration, cp, dt, rich_crit_diff=rich_crit_diff, tau=tau,
      small=small, k_t=k_t)


def _implicit_increment(sub, diag, sup, x_diff):
  """Increment d = A^-1 x - x of one backward-Euler diffusion step, solved as
  A d = r with r = x - A x built from the inter-level differences
  `x_diff[k] = x[k] - x[k + 1]` (shape `[n - 1, ...]`) -- valid because each
  row of A sums to 1 (zero-flux boundaries).

  Solving for the full field and subtracting (`A^-1 x - x`) in float32 does
  not preserve constants: the error scales with |x| (static energy ~100-600 K),
  not with the increment. On the T4/T5 states it made the heat diffusion an
  energy source of +0.9/+0.3 W/m2 on CPU (float32 elimination arithmetic
  +1.2/+1.0, diag = 1 - sup - sub rounding -0.3/-0.7;
  heatflux_paper/vdiff_diag_rounding.py), and ~3 W/m2 in the GPU T5 run.
  Here both errors scale with the increment.
  """
  zeros_1 = jnp.zeros_like(x_diff[:1])
  # r[k] = -sub[k] (x[k-1] - x[k]) - sup[k] (x[k+1] - x[k])
  above = jnp.concatenate([zeros_1, x_diff], axis=0)    # x[k-1] - x[k]
  below = jnp.concatenate([x_diff, zeros_1], axis=0)    # x[k] - x[k+1]
  r = -sub * above + sup * below
  return _thomas_solve(sub, diag, sup, r)


def diffuse_temperature_increment(
    temperature, u, v, z_full, p_half, ideal_gas_constant,
    gravity_acceleration, cp, dt, rich_crit_diff=3.0, tau=21600.0,
    small=_SMALL, k_t=None,
):
  """Temperature increment of `diffuse_temperature`, in increment form.

  Diffuses the static energy `T + (g/cp) z` (see `diffuse_temperature`); its
  inter-level differences are formed as dT + (g/cp) dz, never from the full
  static energy, so float32 keeps the increment's precision.
  """
  if k_t is None:
    k_t = young_read_diffusivity(
        temperature, u, v, z_full, gravity_acceleration, cp,
        rich_crit_diff=rich_crit_diff, tau=tau, small=small,
    )
  gcp = gravity_acceleration / cp
  sub, diag, sup = _implicit_coefficients(
      k_t, temperature, z_full, p_half, ideal_gas_constant,
      gravity_acceleration, dt,
  )
  s_diff = (temperature[:-1] - temperature[1:]) + gcp * (z_full[:-1] - z_full[1:])
  return _implicit_increment(sub, diag, sup, s_diff)


def _implicit_coefficients(
    k: jnp.ndarray,
    temperature: jnp.ndarray,
    z_full: jnp.ndarray,
    p_half: jnp.ndarray,
    ideal_gas_constant: float,
    gravity_acceleration: float,
    dt: float,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """(sub, diag, sup) for one backward-Euler step of
  d(phi)/dt = g d/dp (rho K d(phi)/dz) with zero flux at top and bottom.

  `k` is the diffusivity at the interior half-levels, shape `[n - 1, ...]`.
  """
  dz = z_full[:-1] - z_full[1:]  # [n - 1, ...]
  dp_half = p_half[1:] - p_half[:-1]  # [n, ...]
  mu = gravity_acceleration / dp_half  # [n, ...]

  p_half_interior = p_half[1:-1]  # [n - 1, ...]
  rho_half = (
      2 * p_half_interior
      / (ideal_gas_constant * (temperature[1:] + temperature[:-1]))
  )
  nu = rho_half * k / dz  # [n - 1, ...], flux coefficient per interior half-level

  # Zero-padding at top/bottom (insulating boundaries -- see module
  # docstring); take its shape from `nu` (not `mu`), since `p_half` (and
  # hence `mu`) may be broadcastable against fewer horizontal dims than
  # `temperature`/`nu` actually have (e.g. a spatially uniform pressure
  # grid), in which case padding from `mu`'s shape alone would be too small
  # to concatenate against `nu`.
  zeros_1 = jnp.zeros_like(nu[:1])
  nu_below = jnp.concatenate([nu, zeros_1], axis=0)  # nu[k], k=0..n-1 (last=0)
  nu_above = jnp.concatenate([zeros_1, nu], axis=0)  # nu[k-1], k=0..n-1 (first=0)

  sup = -dt * mu * nu_below  # a[k] in Isca's notation (super-diagonal)
  sub = -dt * mu * nu_above  # c[k] in Isca's notation (sub-diagonal)
  diag = 1.0 - sup - sub
  return sub, diag, sup


def isca_full_level_height(
    temperature: jnp.ndarray,
    p_half: jnp.ndarray,
    ideal_gas_constant: float,
    gravity_acceleration: float,
) -> jnp.ndarray:
  """Full-level height as Isca computes it (`press_and_geopot.F90`).

  Hydrostatic integration from the surface (z = 0) to each half level, then
  from the half level below to the full level using Simmons-Burridge
  `alpha = 1 - p_k ln(p_{k+1}/p_k) / (p_{k+1} - p_k)`, with `alpha = 1` for
  the top layer (whose upper boundary is p = 0; Isca's
  `ln_top_level_factor = -1`). Index 0 is the top. Dry (no virtual
  temperature correction).
  """
  rt_g = ideal_gas_constant * temperature / gravity_acceleration  # [n, ...]
  p_hi, p_lo = p_half[1:-1], p_half[2:]  # interior layers 1..n-1
  dlnp = jnp.log(p_lo / p_hi)  # [n-1, ...]
  # thickness of each layer 1..n-1, then heights of half levels 1..n
  dz_layers = rt_g[1:] * dlnp
  z_half_below = jnp.cumsum(dz_layers[::-1], axis=0)[::-1]  # z at half level k for k=1..n-1
  z_half_below = jnp.concatenate([z_half_below, jnp.zeros_like(z_half_below[:1])], axis=0)
  # z_half_below[k] is now the height of half level k+1 (below layer k), k=0..n-1
  alpha_interior = 1.0 - p_hi * dlnp / (p_lo - p_hi)
  alpha = jnp.concatenate([jnp.ones_like(alpha_interior[:1]), alpha_interior], axis=0)
  return z_half_below + rt_g * alpha


def make_step_filter(
    coords: coordinate_systems.CoordinateSystem,
    physics_specs: units_lib.SimUnitsProtocol,
    reference_temperature: typing.Array,
    dt_si: Quantity,
    rich_crit_diff: float = 3.0,
    tau_si: Quantity = 21600.0 * scales.units.s,
    rich_prandtl: float = 0.0,
    diffuse_heat: bool = True,
    isca_heights: bool = False,
    dissipative_heating: bool = False,
) -> time_integration.PyTreeStepFilterFn:
  """Builds a `step_with_filters`-compatible vertical-diffusion filter.

  See module docstring. Always diffuses temperature (static energy). With
  `rich_prandtl > 0` it also diffuses u and v with K_m = rich_prandtl * K_t.
  The default 0 is the column-model setting; Isca's 3D T85 reference
  (`small_giant_planet_t85_low_diss_consv_energy_del_flux_0.0`) uses
  `rich_prandtl = 1.0`, so it diffuses momentum too. The Richardson number
  uses the dycore's actual wind shear (`vor_div_to_uv_nodal`), not zero.
  Momentum diffusion is applied as a vorticity/divergence increment from
  the change in u and v; no frictional heating is added for it.
  `diffuse_heat=False` skips the temperature diffusion (momentum-only
  sensitivity tests). `isca_heights=True` computes the full-level heights
  used in `dz` the way Isca does (`isca_full_level_height`) instead of with
  dinosaur's `get_geopotential_on_sigma`; the two differ mainly in the top
  layer, where dinosaur's choice gives a spurious nonzero K at the top
  interface.

  Args:
    coords: horizontal and vertical discretization.
    physics_specs: physical constants.
    reference_temperature: horizontal reference temperature at all
      altitudes (same array passed to `PrimitiveEquations`/`grey_radiation`
      /`dry_convection` for this run).
    dt_si: the timestep this filter is applied at -- typically the full RK
      step's `dt` (i.e. the same `dt` passed to `imex_rk_sil3`), since
      `step_with_filters` applies filters once per full step, not once per
      RK stage.
    rich_crit_diff: critical Richardson number, see `young_read_diffusivity`.
    tau_si: fixed overturning timescale, see `young_read_diffusivity`.

  Returns:
    A filter function suitable for `time_integration.step_with_filters`.
  """
  dt = physics_specs.nondimensionalize(dt_si)
  tau = physics_specs.nondimensionalize(tau_si)
  small = physics_specs.nondimensionalize(
      _SMALL * scales.units.m**2 / scales.units.s**2)
  boundaries = coords.vertical.boundaries[:, np.newaxis, np.newaxis]
  ref_temp = reference_temperature[:, np.newaxis, np.newaxis]

  def state_filter(
      state: primitive_equations.State,
      t00_nodal=None,
  ) -> primitive_equations.State:
    # t00_nodal: per-level nodal constant [levels, 1, 1] added back when the state is a
    # t00-offset CARRIER (jupiter_gcm_utils.imex_rk_sil3_t00_offset); increments are then
    # added to the carrier directly, so they keep float32 precision.
    nodal_temperature_variation = coords.horizontal.to_nodal(
        state.temperature_variation
    )
    temperature = ref_temp + nodal_temperature_variation
    if t00_nodal is not None:
      temperature = temperature + t00_nodal
    nodal_log_surface_pressure = coords.horizontal.to_nodal(
        state.log_surface_pressure
    )
    nodal_surface_pressure = jnp.exp(nodal_log_surface_pressure)
    p_half = boundaries * nodal_surface_pressure

    # clip=False, as the dycore's own winds: clip=True gives a spurious
    # pole-row shear (heatflux_paper/polerow_diagnosis.md).
    u, v = spherical_harmonic.vor_div_to_uv_nodal(
        coords.horizontal, state.vorticity, state.divergence, clip=False
    )
    if isca_heights:
      z_full = isca_full_level_height(
          temperature, p_half, physics_specs.R, physics_specs.g)
    else:
      z_full = primitive_equations.get_geopotential_on_sigma(
          temperature,
          nodal_orography=jnp.zeros_like(temperature[0]),
          sigma=coords.vertical,
          gravity_acceleration=physics_specs.g,
          ideal_gas_constant=physics_specs.R,
      ) / physics_specs.g

    if diffuse_heat:
      d_temperature = diffuse_temperature_increment(  # increment form (precision)
          temperature, u, v, z_full, p_half,
          physics_specs.R, physics_specs.g, physics_specs.Cp, dt,
          rich_crit_diff=rich_crit_diff, tau=tau, small=small,
      )
    else:
      d_temperature = jnp.zeros_like(temperature)
    new_temperature_variation = state.temperature_variation + coords.horizontal.to_modal(d_temperature)
    if rich_prandtl == 0.0:
      return dataclasses.replace(
          state, temperature_variation=new_temperature_variation
      )

    k_m = rich_prandtl * young_read_diffusivity(
        temperature, u, v, z_full, physics_specs.g, physics_specs.Cp,
        rich_crit_diff=rich_crit_diff, tau=tau, small=small,
    )
    sub, diag, sup = _implicit_coefficients(
        k_m, temperature, z_full, p_half, physics_specs.R, physics_specs.g, dt,
    )
    du = _implicit_increment(sub, diag, sup, u[:-1] - u[1:])
    dv = _implicit_increment(sub, diag, sup, v[:-1] - v[1:])
    if dissipative_heating:
      # Isca vert_diff (do_conserve_energy): the KE removed by momentum diffusion is
      # returned locally as heat, -((u + du/2) du + (v + dv/2) dv) / cp.
      heat = -((u + 0.5 * du) * du + (v + 0.5 * dv) * dv) / physics_specs.Cp
      new_temperature_variation = new_temperature_variation + coords.horizontal.to_modal(heat)
    dvor, ddiv = spherical_harmonic.uv_nodal_to_vor_div_modal(
        coords.horizontal, du, dv
    )
    return dataclasses.replace(
        state,
        temperature_variation=new_temperature_variation,
        vorticity=state.vorticity + dvor,
        divergence=state.divergence + ddiv,
    )

  step_filter = time_integration.runge_kutta_step_filter(state_filter)

  def with_t00(t00_modal):
    # Filter acting directly on the t00-offset carrier state (see state_filter).
    t00_nodal = jnp.asarray(t00_modal)[:, None, None] / spherical_harmonic._CONSTANT_NORMALIZATION_FACTOR
    return time_integration.runge_kutta_step_filter(
        lambda st: state_filter(st, t00_nodal=t00_nodal))

  step_filter.with_t00 = with_t00
  return step_filter
