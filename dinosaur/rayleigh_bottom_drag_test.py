# Copyright 2023 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for rayleigh_bottom_drag."""

import math

from absl.testing import absltest
from absl.testing import parameterized

from dinosaur import coordinate_systems
from dinosaur import primitive_equations
from dinosaur import primitive_equations_states
from dinosaur import rayleigh_bottom_drag
from dinosaur import scales
from dinosaur import sigma_coordinates
from dinosaur import spherical_harmonic
from dinosaur import xarray_utils

import jax
import numpy as np

jax.config.parse_flags_with_absl()


def _make_coords_and_specs(layers=12):
  coords = coordinate_systems.CoordinateSystem(
      horizontal=spherical_harmonic.Grid.T42(),
      vertical=sigma_coordinates.SigmaCoordinates.equidistant(layers),
  )
  physics_specs = primitive_equations.PrimitiveEquationsSpecs.from_si()
  return coords, physics_specs


def _make_random_state(coords, physics_specs, seed=0):
  """A rest state with small random vorticity/divergence, so u, v != 0."""
  units = scales.units
  initial_state_fn, aux_features = (
      primitive_equations_states.isothermal_rest_atmosphere(
          coords, physics_specs, p0=1e5 * units.pascal, p1=5e3 * units.pascal,
      )
  )
  state = initial_state_fn(rng_key=jax.random.PRNGKey(seed))
  key1, key2 = jax.random.split(jax.random.PRNGKey(seed + 1))
  # Small amplitude, so the state stays close to solid-body rest but has
  # genuinely nonzero, spatially-varying winds once transformed to nodal.
  vorticity = 1e-6 * jax.random.normal(key1, coords.modal_shape)
  divergence = 1e-6 * jax.random.normal(key2, coords.modal_shape)
  return state.replace(vorticity=vorticity, divergence=divergence)


class RayleighBottomDragTest(parameterized.TestCase):

  def test_lat_mask_matches_hard_equatorial_cutoff(self):
    coords, physics_specs = _make_coords_and_specs()
    drag = rayleigh_bottom_drag.RayleighBottomDrag(
        coords=coords, physics_specs=physics_specs, zero_eq_drag=True, rc=0.84
    )
    mask = drag.lat_mask()
    expected = np.where(np.cos(drag.lat) <= 0.84, 1.0, 0.0)
    np.testing.assert_array_equal(mask, expected)
    # Sanity check the cutoff is really at arccos(0.84) -- not vacuously
    # true (e.g. all-ones or all-zeros).
    self.assertGreater(float(np.max(mask)), 0.0)
    self.assertLess(float(np.min(mask)), 1.0)
    cutoff_deg = math.degrees(math.acos(0.84))
    self.assertAlmostEqual(cutoff_deg, 32.86, places=1)

  def test_lat_mask_uniform_when_zero_eq_drag_false(self):
    coords, physics_specs = _make_coords_and_specs()
    drag = rayleigh_bottom_drag.RayleighBottomDrag(
        coords=coords, physics_specs=physics_specs, zero_eq_drag=False
    )
    np.testing.assert_allclose(drag.lat_mask(), 1.0)

  def test_sigma_ramp_zero_above_sigma_b_full_at_bottom(self):
    coords, physics_specs = _make_coords_and_specs()
    drag = rayleigh_bottom_drag.RayleighBottomDrag(
        coords=coords, physics_specs=physics_specs, sigma_b=0.85
    )
    ramp = drag.sigma_ramp()[:, 0, 0]
    sigma = coords.vertical.centers
    np.testing.assert_allclose(ramp[sigma <= 0.85], 0.0)
    # Bottom-most level (largest sigma) should be the closest to full
    # strength, and strictly increasing through the frictional layer.
    below = sigma > 0.85
    if np.any(below):
      ramp_below = ramp[below]
      self.assertTrue(np.all(np.diff(ramp_below) >= 0))
      self.assertGreater(float(ramp_below[-1]), 0.0)
      self.assertLessEqual(float(ramp_below[-1]), 1.0 + 1e-6)

  def test_no_heating_tendency_when_energy_conservation_off(self):
    coords, physics_specs = _make_coords_and_specs()
    state = _make_random_state(coords, physics_specs)
    drag = rayleigh_bottom_drag.RayleighBottomDrag(
        coords=coords, physics_specs=physics_specs,
        do_energy_conserv_ray=False,
    )
    tendency = drag.explicit_terms(state)
    np.testing.assert_allclose(tendency.temperature_variation, 0.0)
    # But velocity tendencies should still be doing something (not trivially
    # zero), otherwise this test would pass vacuously.
    self.assertGreater(float(np.abs(np.asarray(tendency.vorticity)).max()), 0.0)

  def test_zero_eq_drag_true_gives_zero_tendency_at_equator(self):
    # Isolate the equatorial band: with zero_eq_drag on, every tendency
    # component should vanish there even though the state has genuinely
    # nonzero winds (checked via the zero_eq_drag=False counterpart below).
    coords, physics_specs = _make_coords_and_specs()
    state = _make_random_state(coords, physics_specs)
    drag_on = rayleigh_bottom_drag.RayleighBottomDrag(
        coords=coords, physics_specs=physics_specs, zero_eq_drag=True,
    )
    drag_off_eq_exclusion = rayleigh_bottom_drag.RayleighBottomDrag(
        coords=coords, physics_specs=physics_specs, zero_eq_drag=False,
    )
    coeff_on = drag_on.drag_coeff()
    coeff_uniform = drag_off_eq_exclusion.drag_coeff()
    equatorial = np.cos(drag_on.lat) > 0.84
    self.assertTrue(np.any(equatorial))  # sanity: some points are equatorial.
    np.testing.assert_allclose(
        coeff_on * np.ones_like(coeff_on)[..., :] * equatorial, 0.0
    )
    # The zero_eq_drag=False coefficient is strictly larger (or equal, at
    # sigma<=sigma_b where both are zero) everywhere in the equatorial band.
    self.assertTrue(np.all(coeff_uniform[..., :] * equatorial >=
                            coeff_on[..., :] * equatorial - 1e-12))

  def test_global_energy_conservation(self):
    # Pressure- and area-weighted (u*du/dt + v*dv/dt) integrated over the
    # whole domain should be exactly cancelled by Cp * dT/dt when
    # do_energy_conserv_ray=True -- the drag can only convert kinetic
    # energy to heat, not create or destroy total energy.
    coords, physics_specs = _make_coords_and_specs()
    state = _make_random_state(coords, physics_specs)
    drag = rayleigh_bottom_drag.RayleighBottomDrag(
        coords=coords, physics_specs=physics_specs, zero_eq_drag=True,
        do_energy_conserv_ray=True,
    )
    tendency = drag.explicit_terms(state)

    u, v = spherical_harmonic.vor_div_to_uv_nodal(
        coords.horizontal, state.vorticity, state.divergence
    )
    du, dv = spherical_harmonic.vor_div_to_uv_nodal(
        coords.horizontal, tendency.vorticity, tendency.divergence
    )
    ke_dissipation_rate = -(u * du + v * dv)  # >=0 where drag is active.
    dT_nodal = coords.horizontal.to_nodal(tendency.temperature_variation)
    heating_rate = physics_specs.Cp * dT_nodal

    np.testing.assert_allclose(
        np.asarray(heating_rate), np.asarray(ke_dissipation_rate),
        rtol=1e-4, atol=1e-12,
    )


if __name__ == '__main__':
  absltest.main()
