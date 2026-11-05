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

"""Near-surface Rayleigh drag, for use alongside `grey_radiation`.

Ports Isca's `rayleigh_bottom_drag_mod` (`surface_drag` branch,
`do_drag_at_surface=.true.`, the branch actually used by every giant-planet
config this project compares against), as configured in the poster-quality
reference runs (`shallow_sweep_small_planet_dynamics_2.py`/
`small_giant_planet_t85_low_diss_consv_energy_del_flux_*`, traced via
`git_hash_used.txt` to commit e95e2132 on branch `moist_giant_23`).

**Why this exists**: found while investigating why dinosaur's grey-radiation
winds/KE consistently run well above Isca's throughout this project (the
with-diffusion 3D comparison, and the T170 resolution run's runaway growth
before it crashed) -- `jupiter_gcm_utils.build_model_equations`'s
`'grey_radiation'` branch wires together the dycore, `GiantPlanetGreyRadiation`,
and `DryConvectiveAdjustment` only. No drag or sponge term of any kind.
Isca's reference, by contrast, uses *two* -- a top-of-model wave-absorbing
sponge (`damping_driver_mod`, latitude-independent, not physically motivated,
not ported here) and this near-surface Rayleigh drag, which *is* a genuine
physical momentum sink and the one with an equatorial on/off distinction, so
the one worth testing directly as a candidate explanation for the gap.

Reference namelist (`run0150/input.nml`, `rayleigh_bottom_drag_nml`):
`do_drag_at_surface=.true., do_energy_conserv_ray=.true., kf_days=10.0,
variable_drag=.false., zero_eq_drag=.true.` (`sigma_b`/`rc` left at their
Fortran defaults, `0.85`/`0.84`, since neither appears in the written
namelist -- Isca only writes non-default values).

Two pieces, both confirmed directly against `rayleigh_bottom_drag.F90`:

1. **Vertical structure** -- linear drag confined to a near-surface "PBL"
   layer: `du/dt, dv/dt -= kf * sigma_ramp(sigma) * u, v`, where
   `sigma_ramp = max(0, (sigma - sigma_b) / (1 - sigma_b))` ramps from 0 at
   `sigma=sigma_b` to 1 at `sigma=1` (the bottom). Identical in form to
   dinosaur's own existing `held_suarez.HeldSuarezForcingSigma.kv()` (same
   formula, different constants -- Held-Suarez's Earth-like defaults are
   `kf=1/(1 day)`, `sigma_b=0.7`; this module's defaults match Isca's giant
   -planet reference instead, `kf_days=10`, `sigma_b=0.85`).

2. **Latitude structure** (`zero_eq_drag`, this module's main point) -- a
   hard step function, read directly from `surface_drag`'s Fortran:
   `drag_coeff = kf` where `cos(lat) <= rc`, else `0`. With the default
   `rc=0.84`, this is drag OFF within `arccos(0.84) = 32.86` degrees of the
   equator and fully ON (10-day timescale) poleward of that -- the standard
   giant-planet technique of letting an equatorial superrotating jet form
   without artificial bottom friction while still damping momentum buildup
   at higher latitudes. Set `zero_eq_drag=False` for the complementary
   "drag everywhere" variant (Isca's `variable_drag=.false., zero_eq_drag=
   .false.` case, i.e. `drag_coeff = kf` uniformly) -- both are exposed here
   so dinosaur and Isca can be run with matching options. `variable_drag`
   (Isca's smooth exponential-taper third option, for a latitudinally
   -varying "magnetic drag" it doesn't use in this reference config) is not
   ported -- out of scope, since the reference itself never uses it.

**Energy-conserving heating** (`do_energy_conserv_ray`): Isca's
leapfrog-scheme formula includes a `0.5*dt*du` finite-difference correction
term (`dissipative_heat = -cp_inv*((u+0.5*dt*du)*du + (v+0.5*dt*dv)*dv)`) --
a refinement specific to leapfrog's time-centering, not applicable to
dinosaur's IMEX-RK scheme (`imex_rk_sil3`) in the same form, and
`explicit_terms` has no `dt` to use even if it were. This module instead
uses the scheme-agnostic, dt-independent leading-order term: since
`du/dt = -drag_coeff*u` (pure Rayleigh friction), the instantaneous
dissipated power density is exactly `drag_coeff*(u**2+v**2)`, added back as
a temperature tendency `/Cp`. This is the physically-exact continuous-time
heating rate; Isca's extra term is a leapfrog-specific correction, not a
fidelity gap in the underlying physics.
"""

from dinosaur import primitive_equations
from dinosaur import scales
from dinosaur import time_integration
from dinosaur import typing
from dinosaur import units as units_lib

import jax
import jax.numpy as jnp
import numpy as np

Quantity = typing.Quantity


class RayleighBottomDrag(time_integration.ExplicitODE):
  """Isca's near-surface Rayleigh drag (`rayleigh_bottom_drag_mod`)."""

  def __init__(
      self,
      coords: 'primitive_equations.coordinate_systems.CoordinateSystem',
      physics_specs: units_lib.SimUnitsProtocol,
      kf: Quantity = 1 / (10 * scales.units.day),  # pyrefly: ignore[unsupported-operation]
      sigma_b: float = 0.85,
      zero_eq_drag: bool = True,
      rc: float = 0.84,
      do_energy_conserv_ray: bool = True,
  ):
    """Initialize RayleighBottomDrag.

    Args:
      coords: horizontal and vertical discretization.
      physics_specs: object holding physical constants and definition of
        custom units to use for initialization of the state.
      kf: Rayleigh drag coefficient at full strength (Isca's `1/kf_days`).
      sigma_b: sigma level of the top of the frictional "PBL" -- drag ramps
        from 0 at this level to full strength at sigma=1.
      zero_eq_drag: if `True` (matching Isca's actual reference), drag is
        zero within `arccos(rc)` of the equator and `kf` poleward of that.
        If `False`, drag is `kf` uniformly at all latitudes.
      rc: the `cos(lat)` threshold for `zero_eq_drag`'s equatorial cutoff.
      do_energy_conserv_ray: if `True`, add the dissipated kinetic energy
        back as a temperature tendency (see module docstring for how this
        differs from Isca's leapfrog-specific formula).
    """
    self.coords = coords
    self.physics_specs = physics_specs
    self.kf = physics_specs.nondimensionalize(kf)
    self.sigma_b = sigma_b
    self.zero_eq_drag = zero_eq_drag
    self.rc = rc
    self.do_energy_conserv_ray = do_energy_conserv_ray
    self.sigma = coords.vertical.centers
    _, sin_lat = coords.horizontal.nodal_mesh
    self.lat = np.arcsin(sin_lat)

  def sigma_ramp(self):
    """`[levels, 1, 1]`: 0 at `sigma_b`, ramping linearly to 1 at the bottom."""
    ramp = np.maximum(0, (self.sigma - self.sigma_b) / (1 - self.sigma_b))
    return ramp[:, np.newaxis, np.newaxis]

  def lat_mask(self):
    """Same shape as `self.lat`: `1` where drag is on, `0` where it's off."""
    if self.zero_eq_drag:
      return np.where(np.cos(self.lat) <= self.rc, 1.0, 0.0)
    else:
      return np.ones_like(self.lat)

  def drag_coeff(self):
    """`[levels, *lat/lon]`: full `sigma * latitude` drag coefficient."""
    return self.kf * self.sigma_ramp() * self.lat_mask()

  def explicit_terms(
      self, state: primitive_equations.State
  ) -> primitive_equations.State:
    """Computes explicit tendencies due to the Rayleigh bottom drag."""
    aux_state = primitive_equations.compute_diagnostic_state_sigma(
        state=state, coords=self.coords
    )
    coeff = self.drag_coeff()

    # Nodal velocity tendencies -- same `cos_lat_u`/`cos_lat**2` convention
    # as `held_suarez.HeldSuarezForcingSigma.explicit_terms`.
    nodal_velocity_tendency = jax.tree.map(
        lambda x: -coeff * x / self.coords.horizontal.cos_lat**2,
        aux_state.cos_lat_u,
    )

    velocity_tendency = self.coords.horizontal.to_modal(
        nodal_velocity_tendency
    )
    vorticity_tendency = self.coords.horizontal.curl_cos_lat(
        velocity_tendency
    )
    divergence_tendency = self.coords.horizontal.div_cos_lat(
        velocity_tendency
    )

    if self.do_energy_conserv_ray:
      # Dissipated KE -> heat; see module docstring for the dt-independent
      # form used here vs. Isca's leapfrog-specific correction.
      u, v = aux_state.cos_lat_u
      u = u / self.coords.horizontal.cos_lat
      v = v / self.coords.horizontal.cos_lat
      nodal_temperature_tendency = coeff * (u**2 + v**2) / self.physics_specs.Cp
      temperature_tendency = self.coords.horizontal.to_modal(
          nodal_temperature_tendency
      )
    else:
      temperature_tendency = jnp.zeros_like(state.temperature_variation)

    log_surface_pressure_tendency = jnp.zeros_like(state.log_surface_pressure)

    return primitive_equations.State(
        vorticity=vorticity_tendency,  # pyrefly: ignore[unexpected-keyword]
        divergence=divergence_tendency,  # pyrefly: ignore[unexpected-keyword]
        temperature_variation=temperature_tendency,  # pyrefly: ignore[unexpected-keyword]
        log_surface_pressure=log_surface_pressure_tendency,  # pyrefly: ignore[unexpected-keyword]
    )
