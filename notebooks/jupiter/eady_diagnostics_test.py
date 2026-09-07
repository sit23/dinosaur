"""Tests for eady_diagnostics.py.

Run with: pytest notebooks/jupiter/eady_diagnostics_test.py -q
(from the dinosaur repo root, `dino` conda env).
"""
import numpy as np
import xarray as xr
import pytest

import eady_diagnostics as ed

OMEGA_EARTH = 7.292e-5
GRAVITY_EARTH = 9.81
RD_EARTH = 287.0
CP_EARTH = 1005.0


def _earthlike_jet(nlat=3):
  # Standard-atmosphere-like T decreasing with altitude, u increasing with
  # altitude (typical baroclinic-jet vertical shear) -- ascending pressure
  # (200, 500, 850 hPa = top to bottom), uniform across `nlat` latitudes for
  # simplicity in most tests.
  p = np.array([200e2, 500e2, 850e2])
  lat = np.linspace(30.0, 60.0, nlat)
  temp = xr.DataArray(
      np.tile([[220.0], [250.0], [280.0]], (1, nlat)),
      dims=('level', 'lat'), coords={'level': p, 'lat': lat},
  )
  u = xr.DataArray(
      np.tile([[40.0], [20.0], [0.0]], (1, nlat)),
      dims=('level', 'lat'), coords={'level': p, 'lat': lat},
  )
  return u, temp, p, lat


def test_geopotential_height_decreases_with_pressure():
  # Altitude must decrease monotonically as pressure increases (descending
  # through the column) -- the bug this guards against: an earlier version
  # had the opposite sign, making Z increase with pressure instead.
  _, temp, p, _ = _earthlike_jet()
  z = ed.geopotential_height(temp, p, GRAVITY_EARTH, RD_EARTH)
  z_col = z.isel(lat=0).values
  assert z_col[0] == 0.0  # reference level
  assert np.all(np.diff(z_col) < 0)


def test_geopotential_height_matches_hand_calculation():
  _, temp, p, _ = _earthlike_jet(nlat=1)
  z = ed.geopotential_height(temp, p, GRAVITY_EARTH, RD_EARTH)
  # dz = -(R*T_mid/g) * ln(p2/p1), computed independently by hand.
  expected_layer1 = -(RD_EARTH * 235.0 / GRAVITY_EARTH) * np.log(500e2 / 200e2)
  expected_layer2 = -(RD_EARTH * 265.0 / GRAVITY_EARTH) * np.log(850e2 / 500e2)
  np.testing.assert_allclose(z.isel(lat=0).values[1], expected_layer1, rtol=1e-10)
  np.testing.assert_allclose(
      z.isel(lat=0).values[2], expected_layer1 + expected_layer2, rtol=1e-10
  )


def test_potential_temperature_increases_with_height_for_stable_column():
  _, temp, p, _ = _earthlike_jet(nlat=1)
  theta = ed.potential_temperature(temp, p, RD_EARTH, CP_EARTH)
  # p ascends (top to bottom), so theta must *decrease* along the array for
  # a stably-stratified column (theta increases with altitude).
  assert np.all(np.diff(theta.isel(lat=0).values) < 0)


def test_eady_growth_rate_matches_hand_calculation():
  u, temp, p, lat = _earthlike_jet(nlat=3)
  sigma = ed.eady_growth_rate(
      u, temp, p, OMEGA_EARTH, GRAVITY_EARTH, RD_EARTH, CP_EARTH,
      lat_in_degrees=True,
  )
  # Hand-computed for the top layer (200-500 hPa) at 45N, independently of
  # the implementation: dz1 ~ -6299.6 m, du/dz ~ (20-40)/dz1 ~ 3.175e-3 /s,
  # theta_200~348.36K, theta_500~304.72K, theta_mid~326.54K,
  # dtheta/dz ~ (304.72-348.36)/dz1 ~ 6.928e-3 K/m,
  # N^2 = (g/theta_mid)*dtheta/dz ~ 2.081e-4, N ~ 0.014426 /s,
  # f(45N) = 2*omega*sin(45deg) ~ 1.0313e-4 /s,
  # sigma = 0.31*f*|du/dz|/N ~ 7.03e-6 /s.
  sigma_45n_top = sigma.sel(lat=45.0, method='nearest').isel(level=0).item()
  np.testing.assert_allclose(sigma_45n_top, 7.03e-6, rtol=2e-2)

  # Sane physical bounds throughout: a real (not NaN/inf), positive,
  # non-absurd growth rate (e-folding timescale between ~1 hour and ~1 year)
  # for this Earth-like jet at every point.
  assert np.all(np.isfinite(sigma.values))
  assert np.all(sigma.values > 0)
  efold_days = 1 / sigma.values / 86400
  assert np.all(efold_days > 1 / 24) and np.all(efold_days < 365)


def test_eady_growth_rate_output_shape_is_one_level_shorter():
  u, temp, p, lat = _earthlike_jet(nlat=4)
  sigma = ed.eady_growth_rate(
      u, temp, p, OMEGA_EARTH, GRAVITY_EARTH, RD_EARTH, CP_EARTH,
  )
  assert sigma.sizes['level'] == len(p) - 1
  assert sigma.sizes['lat'] == 4
  # midpoint pressure coordinates, not the input's own level values.
  np.testing.assert_allclose(sigma['level'].values, 0.5 * (p[:-1] + p[1:]))


def test_eady_growth_rate_zero_shear_gives_zero_growth():
  # No vertical wind shear -> no baroclinic instability -> sigma = 0
  # everywhere, regardless of stratification.
  _, temp, p, lat = _earthlike_jet(nlat=3)
  u_uniform = xr.zeros_like(temp) + 10.0
  sigma = ed.eady_growth_rate(
      u_uniform, temp, p, OMEGA_EARTH, GRAVITY_EARTH, RD_EARTH, CP_EARTH,
  )
  np.testing.assert_allclose(sigma.values, 0.0, atol=1e-20)


def test_eady_growth_rate_scales_linearly_with_shear():
  u, temp, p, lat = _earthlike_jet(nlat=3)
  sigma = ed.eady_growth_rate(
      u, temp, p, OMEGA_EARTH, GRAVITY_EARTH, RD_EARTH, CP_EARTH,
  )
  sigma_2x = ed.eady_growth_rate(
      2 * u, temp, p, OMEGA_EARTH, GRAVITY_EARTH, RD_EARTH, CP_EARTH,
  )
  np.testing.assert_allclose(sigma_2x.values, 2 * sigma.values, rtol=1e-10)


def test_unstable_layer_is_floored_not_raised():
  # A layer with theta *decreasing* with height (locally unstable) must not
  # raise (sqrt of a negative number) or return NaN/inf -- the min_n_squared
  # floor should keep this finite, per the function's documented behavior.
  p = np.array([200e2, 500e2, 850e2])
  lat = np.array([45.0])
  temp = xr.DataArray(
      np.array([[280.0], [250.0], [220.0]]),  # inverted: warm aloft
      dims=('level', 'lat'), coords={'level': p, 'lat': lat},
  )
  u = xr.DataArray(
      np.array([[40.0], [20.0], [0.0]]),
      dims=('level', 'lat'), coords={'level': p, 'lat': lat},
  )
  sigma = ed.eady_growth_rate(
      u, temp, p, OMEGA_EARTH, GRAVITY_EARTH, RD_EARTH, CP_EARTH,
  )
  assert np.all(np.isfinite(sigma.values))


if __name__ == '__main__':
  pytest.main([__file__, '-q'])
