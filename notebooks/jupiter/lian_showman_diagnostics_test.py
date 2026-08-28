"""Tests for lian_showman_diagnostics.py.

Run with: pytest notebooks/jupiter/lian_showman_diagnostics_test.py -q
(from the dinosaur repo root, `dino` conda env).
"""
import numpy as np
import xarray as xr
import pytest

import lian_showman_diagnostics as lsd


def _synthetic_dataset(nlon=32, nlat=16, ntime=6, seed=0):
  rng = np.random.default_rng(seed)
  lon = np.linspace(0, 360, nlon, endpoint=False)
  lat = np.linspace(-80, 80, nlat)
  time = np.arange(ntime)
  u = xr.DataArray(
      rng.normal(size=(ntime, nlon, nlat)), dims=('time', 'lon', 'lat'),
      coords={'time': time, 'lon': lon, 'lat': lat},
  )
  v = xr.DataArray(
      rng.normal(size=(ntime, nlon, nlat)), dims=('time', 'lon', 'lat'),
      coords={'time': time, 'lon': lon, 'lat': lat},
  )
  return u, v


def test_eddy_flux_zero_for_zonally_symmetric_steady_field():
  # A field with no lon or time dependence at all has zero eddy flux by
  # construction (both traveling and stationary terms vanish).
  lat = np.linspace(-80, 80, 16)
  lon = np.linspace(0, 360, 32, endpoint=False)
  time = np.arange(5)
  base = np.sin(np.deg2rad(lat)) * 10
  u = xr.DataArray(
      np.tile(base, (5, 32, 1)), dims=('time', 'lon', 'lat'),
      coords={'time': time, 'lon': lon, 'lat': lat},
  )
  v = xr.DataArray(np.zeros_like(u.values) + 1.0, dims=u.dims, coords=u.coords)
  result = lsd.eddy_flux(u, v)
  np.testing.assert_allclose(result['traveling'].values, 0.0, atol=1e-12)
  np.testing.assert_allclose(result['stationary'].values, 0.0, atol=1e-12)


def test_eddy_flux_detects_traveling_wave():
  # A longitude-time traveling wave in u correlated with a fixed-phase wave
  # in v should show up as a nonzero *traveling* flux, and near-zero
  # stationary flux (since the time-mean of a traveling wave averages out
  # towards zero zonal structure, for a long-enough/well-sampled window).
  nlon, ntime = 64, 64
  lon = np.linspace(0, 2 * np.pi, nlon, endpoint=False)
  lat = np.array([0.0])
  t = np.linspace(0, 2 * np.pi, ntime, endpoint=False)
  phase = lon[None, :] - t[:, None]  # eastward-traveling wavenumber-1 wave
  u = xr.DataArray(
      np.sin(phase)[:, :, None], dims=('time', 'lon', 'lat'),
      coords={'time': np.arange(ntime), 'lon': np.rad2deg(lon), 'lat': lat},
  )
  v = xr.DataArray(
      np.sin(phase)[:, :, None], dims=u.dims, coords=u.coords,
  )  # perfectly correlated with u -> positive momentum flux
  result = lsd.eddy_flux(u, v)
  assert float(result['traveling'].isel(lat=0)) > 0.1
  assert abs(float(result['stationary'].isel(lat=0))) < 1e-8


def test_eddy_flux_detects_stationary_pattern():
  # A fixed-in-time (but longitude-varying) pattern correlated between u, v
  # should show up as *stationary* flux, with zero traveling flux (no time
  # variability at all here).
  nlon, ntime = 64, 5
  lon = np.linspace(0, 2 * np.pi, nlon, endpoint=False)
  lat = np.array([0.0])
  pattern = np.sin(lon)
  u = xr.DataArray(
      np.tile(pattern, (ntime, 1))[:, :, None], dims=('time', 'lon', 'lat'),
      coords={'time': np.arange(ntime), 'lon': np.rad2deg(lon), 'lat': lat},
  )
  v = xr.DataArray(np.tile(pattern, (ntime, 1))[:, :, None], dims=u.dims, coords=u.coords)
  result = lsd.eddy_flux(u, v)
  assert float(result['stationary'].isel(lat=0)) > 0.1
  np.testing.assert_allclose(result['traveling'].values, 0.0, atol=1e-12)


def test_meridional_divergence_sign_and_units():
  # flux = -sin(lat) should have d(flux)/dy > 0 near the equator (flux
  # decreasing with y there... check via a simple known analytic case:
  # flux(y) = y  ->  d(flux)/dy = 1 everywhere  ->  -d/dy = -1.
  radius = 7.0e7
  lat_deg = np.linspace(-10, 10, 21)  # small angle so y ~ radius*lat holds well
  y = radius * np.deg2rad(lat_deg)
  flux = xr.DataArray(y, dims=('lat',), coords={'lat': lat_deg})
  result = lsd.meridional_divergence(flux, radius=radius)
  np.testing.assert_allclose(result.values, -1.0, atol=1e-6)


def test_coriolis_acceleration_matches_2omega_sinlat_v():
  omega = 1.7585e-4
  lat_deg = np.array([-30.0, 0.0, 30.0, 60.0])
  v_bar = xr.DataArray([2.0, 2.0, 2.0, 2.0], dims=('lat',), coords={'lat': lat_deg})
  result = lsd.coriolis_acceleration(v_bar, omega=omega)
  expected = 2 * omega * np.sin(np.deg2rad(lat_deg)) * 2.0
  np.testing.assert_allclose(result.values, expected)


def test_rhines_scale_matches_formula():
  omega, radius = 1.7585e-4, 71492e3
  u_rms, lat = 50.0, 20.0
  result = lsd.rhines_scale(u_rms, lat, omega, radius)
  beta = 2 * omega * np.cos(np.deg2rad(lat)) / radius
  expected = np.pi * np.sqrt(2 * u_rms / beta)
  assert result == pytest.approx(expected)


def test_meridional_streamfunction_recovers_v_by_construction():
  # For a v_bar that's constant with pressure, psi should be a straight
  # line in p (d(psi)/dp = -v_bar = const), and d(psi)/dp computed via
  # central differences should recover v_bar (up to sign) at interior
  # points.
  p = np.array([100.0, 300.0, 600.0, 1000.0])  # ascending, arbitrary units
  v_const = 5.0
  v_bar = xr.DataArray(np.full(len(p), v_const), dims=('level',), coords={'level': np.arange(len(p))})
  psi = lsd.meridional_streamfunction(v_bar, p, level_dim='level')
  # psi(p_top) = 0 by construction
  assert psi.values[0] == pytest.approx(0.0)
  # d(psi)/dp (central difference at interior points) should equal -v_bar
  dpsi_dp = np.gradient(psi.values, p)
  np.testing.assert_allclose(dpsi_dp[1:-1], -v_const, rtol=1e-6)


def test_eddy_forcing_metric_zero_when_no_eddy_acceleration():
  lat_deg = np.linspace(-80, 80, 8)
  level = np.arange(4)
  p_half = xr.DataArray(np.array([0.0, 2.5e4, 5e4, 7.5e4, 1e5]), dims=('level',))
  eddy_accel = xr.DataArray(
      np.zeros((4, 8)), dims=('level', 'lat'), coords={'level': level, 'lat': lat_deg},
  )
  result = lsd.eddy_forcing_metric(
      eddy_accel, p_half, p_forcing_top=1e5, gravity=22.88,
      level_dim='level', lat_dim='lat',
  )
  assert result == pytest.approx(0.0)


def test_eddy_forcing_metric_ignores_below_forcing_top():
  # Put a huge acceleration only in a layer entirely below p_forcing_top;
  # the metric should come out as zero (that layer excluded), not huge.
  lat_deg = np.linspace(-80, 80, 4)
  p_half = xr.DataArray(np.array([0.0, 1e4, 1.1e5]), dims=('level',))  # 2 layers
  eddy_accel = xr.DataArray(
      np.array([[0.0, 0.0, 0.0, 0.0], [1e10, 1e10, 1e10, 1e10]]),
      dims=('level', 'lat'), coords={'level': [0, 1], 'lat': lat_deg},
  )
  result = lsd.eddy_forcing_metric(
      eddy_accel, p_half, p_forcing_top=1e4, gravity=22.88,
      level_dim='level', lat_dim='lat',
  )
  assert result == pytest.approx(0.0)


if __name__ == '__main__':
  import sys
  sys.exit(pytest.main([__file__, '-v']))
