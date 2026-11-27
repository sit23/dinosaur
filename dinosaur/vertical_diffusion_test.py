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

"""Tests for vertical_diffusion."""

from absl.testing import absltest
from absl.testing import parameterized

from dinosaur import vertical_diffusion

import jax
import jax.numpy as jnp
import numpy as np

jax.config.parse_flags_with_absl()


class YoungReadDiffusivityTest(parameterized.TestCase):

  def test_zero_for_strongly_stable_column(self):
    # Isothermal -> static energy T + (g/cp)z strictly *increasing* upward
    # (more stable than the neutral/dry-adiabatic case) -> Ri >> Ri_crit
    # everywhere -> K_t=0, with no wind shear.
    n, shape = 6, (2, 3)
    z_full = np.linspace(5e4, 0, n)
    temperature = 150.0 * np.ones(n)
    temperature = temperature[:, np.newaxis, np.newaxis] * np.ones((1,) + shape)
    z_full_b = z_full[:, np.newaxis, np.newaxis] * np.ones((1,) + shape)
    u = v = jnp.zeros_like(temperature)

    k_t = vertical_diffusion.young_read_diffusivity(
        jnp.asarray(temperature), u, v, jnp.asarray(z_full_b),
        gravity_acceleration=9.8, cp=1.2e4, rich_crit_diff=3.0, tau=21600.0,
    )
    np.testing.assert_allclose(k_t, 0.0)

  def test_full_mixing_for_unstable_stratification(self):
    # Warmer with height (in dry-static-energy terms) -> unstable -> fri=1
    # regardless of Ri_crit, K_t = dz**2 / (3*tau) exactly.
    n, shape = 6, (2, 3)
    tau = 21600.0
    g, cp = 9.8, 1.2e4
    z_full = np.linspace(5e4, 0, n)  # top to bottom.
    dz = z_full[0] - z_full[1]
    # Static energy T + (g/cp)z strictly *increasing* downward (index
    # increasing, i.e. *lower* aloft than at depth) makes every interface
    # unstable (b <= 0 in the module's convention, since
    # b = g*(s[:-1]-s[1:])/s[1:] and s[:-1] is the level above s[1:]).
    static_energy = 400.0 + np.arange(n) * 50.0
    temperature = static_energy - (g / cp) * z_full
    temperature = temperature[:, np.newaxis, np.newaxis] * np.ones((1,) + shape)
    z_full_b = z_full[:, np.newaxis, np.newaxis] * np.ones((1,) + shape)
    u = v = jnp.zeros_like(temperature)

    k_t = vertical_diffusion.young_read_diffusivity(
        jnp.asarray(temperature), u, v, jnp.asarray(z_full_b),
        gravity_acceleration=g, cp=cp, rich_crit_diff=3.0, tau=tau,
    )
    expected = dz**2 / (3 * tau)
    np.testing.assert_allclose(k_t, expected, rtol=1e-5)

  def test_matches_formula_for_marginal_richardson_number(self):
    # A single interface with a hand-picked buoyancy/shear ratio, checked
    # directly against the young_read_jupiter_diffusivity formula in
    # Isca's diffusivity.F90 (see module docstring): fri=(1-Ri/Ri_crit)**3,
    # K_t = fri * dz**2 / (3*tau).
    g, cp, tau, rich_crit = 9.8, 1.2e4, 21600.0, 3.0
    z_full = jnp.array([1000.0, 0.0])[:, jnp.newaxis]
    dz = 1000.0
    # Choose T so that static energy s decreases with height by a known
    # amount, and u so the shear gives a known, nonzero Ri < rich_crit.
    ds = 10.0  # s[0] - s[1], with s increasing downward (stable): b>0.
    t_bottom = 150.0
    s_bottom = t_bottom + (g / cp) * 0.0
    s_top = s_bottom + ds
    t_top = s_top - (g / cp) * 1000.0
    temperature = jnp.array([t_top, t_bottom])[:, jnp.newaxis]
    b = g * ds / s_bottom
    du = 20.0  # large enough shear to bring Ri comfortably below rich_crit.
    u = jnp.array([du, 0.0])[:, jnp.newaxis]
    v = jnp.zeros_like(u)
    ri = b * dz / du**2
    self.assertLess(ri, rich_crit)  # sanity check on the hand-picked values.

    k_t = vertical_diffusion.young_read_diffusivity(
        temperature, u, v, z_full, gravity_acceleration=g, cp=cp,
        rich_crit_diff=rich_crit, tau=tau,
    )
    expected_fri = (1.0 - ri / rich_crit) ** 3
    expected_k_t = expected_fri * dz**2 / (3 * tau)
    np.testing.assert_allclose(k_t[0, 0], expected_k_t, rtol=1e-5)


  def test_same_diffusivity_in_si_and_nondimensional_units(self):
    # Regression test: the Richardson-number shear floor must be passed in
    # the same units as u**2. With Isca's SI floor (1e-4 m^2/s^2) applied to
    # nondimensional winds it dominated the shear and gave Ri ~ 0 (full
    # mixing) in stable layers. Reduced-Jupiter scales as in this project.
    length, time = 25559e3, 1 / (2 * 1.0124e-4)
    vel = length / time
    g, cp, tau, rich_crit = 7.77, 1.236e4, 21600.0, 3.0
    z = jnp.array([3000.0, 1500.0, 0.0])[:, jnp.newaxis]
    # Stable (static energy increases upward, b*dz ~ 110 m^2/s^2) with
    # 8 m/s shear per layer: Ri ~ 1.7, so K depends on the shear term.
    temperature = jnp.array([150.5, 150.0, 149.5])[:, jnp.newaxis]
    u = jnp.array([16.0, 8.0, 0.0])[:, jnp.newaxis]
    v = jnp.zeros_like(u)
    k_si = vertical_diffusion.young_read_diffusivity(
        temperature, u, v, z, g, cp, rich_crit_diff=rich_crit, tau=tau,
    )
    k_nd = vertical_diffusion.young_read_diffusivity(
        temperature, u / vel, v / vel, z / length, g / (length / time**2),
        cp / vel**2, rich_crit_diff=rich_crit, tau=tau / time,
        small=1e-4 / vel**2,
    )
    full_mixing = 1500.0**2 / (3 * tau)
    # stable but shear-driven: partial mixing, well below the full-mixing value
    self.assertTrue(np.all((np.asarray(k_si) > 0) & (np.asarray(k_si) < 0.5 * full_mixing)))
    np.testing.assert_allclose(k_nd * length**2 / time, k_si, rtol=1e-4)


class DiffuseTemperatureTest(parameterized.TestCase):

  def test_conserves_pressure_weighted_column_energy(self):
    rng = np.random.RandomState(0)
    n, shape = 15, (2, 3)
    p_half = np.linspace(1e3, 3e5, n + 1)[:, np.newaxis, np.newaxis] * np.ones(
        (1,) + shape
    )
    z_full = np.linspace(1e5, 0, n)[:, np.newaxis, np.newaxis] * np.ones(
        (1,) + shape
    )
    # Perturb temperature away from a smooth profile so some interfaces are
    # locally unstable and diffusion actually does something.
    temperature = 150.0 + 0.5e-3 * (1e5 - z_full) + rng.uniform(
        -5, 5, size=(n,) + shape
    )
    u = v = jnp.zeros(temperature.shape)

    t_new = vertical_diffusion.diffuse_temperature(
        jnp.asarray(temperature), u, v, jnp.asarray(z_full),
        jnp.asarray(p_half), ideal_gas_constant=3700.0,
        gravity_acceleration=9.8, cp=1.2e4, dt=1800.0,
    )
    dp_half = p_half[1:] - p_half[:-1]
    e0 = np.sum(dp_half * temperature, axis=0)
    e1 = np.sum(dp_half * np.asarray(t_new), axis=0)
    np.testing.assert_allclose(e1, e0, rtol=1e-5)

  def test_float32_increment_conserves_energy_tightly(self):
    # Round-4 review (greyrad): solving for the FULL static energy in float32
    # (old code) leaked energy at ~1e-7 of |s| per step (T5: +0.3-0.9 W/m2).
    # The increment form must conserve sum(dp dT) to roundoff of the
    # INCREMENT, whatever constant T is offset by.
    rng = np.random.RandomState(1)
    n, shape = 40, (8, 6)
    p_half = (3e5 * np.exp(-4.5 * (1 - np.linspace(0, 1, n + 1))))
    p_half[0] = 0.0
    p_half = p_half[:, np.newaxis, np.newaxis] * np.ones((1,) + shape)
    z_full = np.linspace(2.5e5, 0, n)[:, np.newaxis, np.newaxis] * np.ones(
        (1,) + shape)
    base = 110.0 + 1.8e-3 * (2.5e5 - z_full)  # ~110-560 K, stable aloft
    temperature = base + rng.uniform(-3, 3, size=(n,) + shape)
    u = rng.uniform(-30, 30, size=(n,) + shape)
    v = rng.uniform(-30, 30, size=(n,) + shape)
    dp_half = p_half[1:] - p_half[:-1]
    for offset in (0.0, 300.0):
      args = [temperature + offset, u, v, z_full, p_half]
      d32 = np.asarray(vertical_diffusion.diffuse_temperature_increment(
          *[jnp.asarray(a, jnp.float32) for a in args],
          ideal_gas_constant=3750.0, gravity_acceleration=7.77,
          cp=3750.0 / 0.3034, dt=600.0), np.float64)
      leak = np.abs(np.sum(dp_half * d32, axis=0))
      scale = np.sum(dp_half * np.abs(d32), axis=0)
      self.assertGreater(scale.min(), 0.0)
      np.testing.assert_array_less(leak, 1e-5 * scale + 1e-30)

  def test_no_change_for_stable_quiescent_column(self):
    # Isothermal (static energy strictly increasing upward -- more stable
    # than the neutral/dry-adiabatic case), zero wind -> K_t=0 everywhere
    # -> exact no-op.
    n, shape = 10, (1, 1)
    z_full = np.linspace(1e5, 0, n)
    temperature = 150.0 * np.ones(n)
    temperature = temperature[:, np.newaxis, np.newaxis] * np.ones((1,) + shape)
    z_full_b = z_full[:, np.newaxis, np.newaxis] * np.ones((1,) + shape)
    p_half = np.linspace(1e3, 3e5, n + 1)[:, np.newaxis, np.newaxis] * np.ones(
        (1,) + shape
    )
    u = v = jnp.zeros_like(temperature)

    t_new = vertical_diffusion.diffuse_temperature(
        jnp.asarray(temperature), u, v, jnp.asarray(z_full_b),
        jnp.asarray(p_half), ideal_gas_constant=3700.0,
        gravity_acceleration=9.8, cp=1.2e4, dt=1800.0,
    )
    np.testing.assert_allclose(t_new, temperature, atol=1e-6)

  def test_smooths_an_isolated_local_instability(self):
    n, shape = 12, (1, 1)
    z_full = np.linspace(1e5, 0, n)
    temperature = 150.0 * np.ones(n)  # isothermal background: stable.
    temperature[6] -= 10.0  # an isolated cold anomaly -> local instability.
    temperature = temperature[:, np.newaxis, np.newaxis] * np.ones((1,) + shape)
    z_full_b = z_full[:, np.newaxis, np.newaxis] * np.ones((1,) + shape)
    p_half = np.linspace(1e3, 3e5, n + 1)[:, np.newaxis, np.newaxis] * np.ones(
        (1,) + shape
    )
    u = v = jnp.zeros_like(temperature)

    t_new = np.asarray(vertical_diffusion.diffuse_temperature(
        jnp.asarray(temperature), u, v, jnp.asarray(z_full_b),
        jnp.asarray(p_half), ideal_gas_constant=3700.0,
        gravity_acceleration=9.8, cp=1.2e4, dt=1800.0,
    ))
    # The anomaly should be damped (partially relaxed toward its
    # neighbours), and levels far from it should be essentially untouched.
    self.assertGreater(t_new[6, 0, 0], temperature[6, 0, 0])
    np.testing.assert_allclose(t_new[0, 0, 0], temperature[0, 0, 0], atol=1e-6)
    np.testing.assert_allclose(t_new[-1, 0, 0], temperature[-1, 0, 0], atol=1e-6)


  def test_leaves_an_exact_dry_adiabat_unchanged(self):
    # A column already exactly on the dry adiabat (uniform dry static
    # energy T + (g/cp)z) is the physically correct "well-mixed" state and
    # should be a fixed point of diffusion -- not isothermal. This is a
    # regression test for a bug where an earlier version of
    # `diffuse_temperature` diffused raw T directly instead of static
    # energy, which relaxed columns toward isothermal instead.
    n, shape = 10, (1, 1)
    g, cp = 9.8, 1.2e4
    gcp = g / cp
    z_full = np.linspace(1e5, 0, n)
    static_energy = 250.0  # uniform -> exactly on the dry adiabat.
    temperature = static_energy - gcp * z_full
    temperature = temperature[:, np.newaxis, np.newaxis] * np.ones((1,) + shape)
    z_full_b = z_full[:, np.newaxis, np.newaxis] * np.ones((1,) + shape)
    p_half = np.linspace(1e3, 3e5, n + 1)[:, np.newaxis, np.newaxis] * np.ones(
        (1,) + shape
    )
    # Strong shear everywhere, so Ri is small and K_t is large and
    # nonzero -- otherwise this would trivially pass with K_t=0.
    u = jnp.asarray(np.linspace(0, 100, n))[:, jnp.newaxis, jnp.newaxis] * np.ones(
        (1,) + shape
    )
    v = jnp.zeros_like(u)

    k_t = vertical_diffusion.young_read_diffusivity(
        jnp.asarray(temperature), u, v, jnp.asarray(z_full_b),
        gravity_acceleration=g, cp=cp, rich_crit_diff=3.0, tau=21600.0,
    )
    self.assertGreater(float(jnp.max(k_t)), 0.0)  # sanity check: not trivial.

    t_new = vertical_diffusion.diffuse_temperature(
        jnp.asarray(temperature), u, v, jnp.asarray(z_full_b),
        jnp.asarray(p_half), ideal_gas_constant=3700.0,
        gravity_acceleration=g, cp=cp, dt=1800.0,
    )
    np.testing.assert_allclose(t_new, temperature, atol=1e-4)


class ThomasSolveTest(parameterized.TestCase):

  def test_matches_dense_linear_solve(self):
    rng = np.random.RandomState(0)
    n = 8
    sub = rng.uniform(-0.3, -0.05, size=n)
    sup = rng.uniform(-0.3, -0.05, size=n)
    sub[0] = 0.0
    sup[-1] = 0.0
    diag = 1.0 - sub - sup  # diagonally dominant, matching `diffuse_temperature`.
    rhs = rng.uniform(100, 300, size=n)

    dense = np.diag(diag) + np.diag(sub[1:], k=-1) + np.diag(sup[:-1], k=1)
    expected = np.linalg.solve(dense, rhs)

    # Reshape to the [n, ...] convention `_thomas_solve` expects.
    result = vertical_diffusion._thomas_solve(  # pylint: disable=protected-access
        jnp.asarray(sub)[:, jnp.newaxis],
        jnp.asarray(diag)[:, jnp.newaxis],
        jnp.asarray(sup)[:, jnp.newaxis],
        jnp.asarray(rhs)[:, jnp.newaxis],
    )
    np.testing.assert_allclose(result[:, 0], expected, rtol=1e-5)


if __name__ == '__main__':
  absltest.main()
