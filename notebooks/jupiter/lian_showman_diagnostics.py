"""Eddy-flux and related diagnostics from Lian & Showman (2008), Section 2.2.

Implements the traveling/stationary eddy decomposition (their Eq. 7, following
Karoly et al. 1998), the eddy-forcing metric (Eq. 8), the mean-meridional
overturning streamfunction (Section 3.2, Fig. 9), and the Rhines scale
(Section 3.3, Fig. 14) -- for checking GCM output directly against the
paper's Figs. 7, 8, 9, 10, 11, 13, 14, 17, 20.

All functions take/return plain `xarray.DataArray`s with dimensions named
`time`, `lon`, `lat` (default names, overridable), plus whatever other
dimensions (e.g. a vertical level) the caller's data has -- no assumptions
about variable names, vertical-coordinate convention, or units beyond "lat is
in radians" (pass `lat_in_degrees=True` to any function that needs latitude
values directly, e.g. for Coriolis/beta, if your `lat` coordinate is in
degrees, as is typical for saved NetCDF output). This is deliberately
decoupled from any one model's output conventions so the same functions work
on dinosaur (sigma levels, 'u'/'v'/'temperature'), Isca (pressure levels,
'ucomp'/'vcomp'/'temp'), or SpeedyWeather.jl output alike -- the caller
selects/renames variables and dimensions before calling in.
"""

from __future__ import annotations

import numpy as np
import xarray as xr


def _lat_radians(lat: xr.DataArray, lat_in_degrees: bool) -> xr.DataArray:
  return np.deg2rad(lat) if lat_in_degrees else lat


def eddy_flux(
    a: xr.DataArray,
    b: xr.DataArray,
    lon_dim: str = 'lon',
    time_dim: str = 'time',
) -> dict[str, xr.DataArray]:
  """Traveling + stationary eddy flux of `a*b`, following Eq. (7)/Karoly et al.

  `a`, `b` should already be restricted to whatever time window is being
  averaged over (e.g. `ds['u'].sel(time=slice(...))`); the time mean here is
  taken over the *entire* remaining `time_dim`, matching the paper's use of a
  fixed averaging interval (e.g. "231 Earth days" in several figures).

  Traveling eddies: `overline([a'b'])`, where `a' = a - time_mean(a)` (deviation
  from the time mean, still a function of longitude) -- captures eddies whose
  spatial pattern changes in time.

  Stationary eddies: `[a_bar* b_bar*]`, where `a_bar* = time_mean(a) -
  zonal_mean(time_mean(a))` (zonal deviation of the *time-mean* field) --
  captures a fixed-in-time zonally-asymmetric pattern, if any (not physically
  expected on a giant planet with no topography, per the paper's own
  discussion, but computed for completeness/diagnostic purposes).

  Returns a dict with 'traveling', 'stationary', 'total' (their sum) --
  each a DataArray with `lon_dim` and `time_dim` both removed (zonal- and
  time-mean), matching e.g. `[u'v'] + [u*v*]` as plotted in Fig. 7.
  """
  a_bar = a.mean(time_dim)
  b_bar = b.mean(time_dim)
  a_prime = a - a_bar
  b_prime = b - b_bar
  traveling = (a_prime * b_prime).mean(lon_dim).mean(time_dim)

  a_star_bar = a_bar - a_bar.mean(lon_dim)
  b_star_bar = b_bar - b_bar.mean(lon_dim)
  stationary = (a_star_bar * b_star_bar).mean(lon_dim)

  return {
      'traveling': traveling,
      'stationary': stationary,
      'total': traveling + stationary,
  }


def meridional_divergence(
    flux: xr.DataArray,
    radius: float,
    lat_dim: str = 'lat',
    lat_in_degrees: bool = True,
) -> xr.DataArray:
  """`-d(flux)/dy`, `y = radius * lat` -- the eddy-induced acceleration term
  in Eq. (7), e.g. `-d/dy([u'v'] + [u*v*])`.

  `flux` must have a `lat_dim` coordinate; returns a DataArray with the same
  dims, in units of `[flux units] / meter` (e.g. m/s^2 if `flux` is m^2/s^2).
  """
  lat_rad = _lat_radians(flux[lat_dim], lat_in_degrees)
  flux_for_diff = flux.assign_coords({lat_dim: lat_rad})
  d_flux_dy = flux_for_diff.differentiate(lat_dim) / radius
  return -d_flux_dy.assign_coords({lat_dim: flux[lat_dim]})


def coriolis_acceleration(
    v_bar: xr.DataArray,
    omega: float,
    lat_dim: str = 'lat',
    lat_in_degrees: bool = True,
) -> xr.DataArray:
  """`f * [v]`, the Coriolis acceleration on the mean-meridional wind (last
  term of Eq. 7). `v_bar` should already be zonal- (and usually time-) mean.
  """
  lat_rad = _lat_radians(v_bar[lat_dim], lat_in_degrees)
  f = 2 * omega * np.sin(lat_rad)
  return f * v_bar


def eddy_forcing_metric(
    eddy_accel: xr.DataArray,
    p_half: xr.DataArray,
    p_forcing_top: float,
    gravity: float,
    lat_dim: str = 'lat',
    level_dim: str = 'level',
    lat_in_degrees: bool = True,
) -> float:
  """`a_eddy`, Eq. (8): the mass-weighted RMS eddy-induced acceleration in the
  forced layer (`p <= p_forcing_top`).

  `eddy_accel`: `-d/dy([u'v']+[u*v*])`, dims `(level_dim, lat_dim)` (already
  zonal- and time-mean; if multiple times/pressure profiles are being
  averaged over, average `eddy_accel` itself first).
  `p_half`: half-level (interface) pressures, dims `(level_dim,)` or
  `(level_dim + 1,)` giving each layer's pressure thickness via
  `diff`; used for the mass weighting `dp/g`.
  `p_forcing_top`: pressure defining the forced layer (same units as
  `p_half`), e.g. `10e5` Pa if `p_half` is in Pa.
  """
  lat_rad = _lat_radians(eddy_accel[lat_dim], lat_in_degrees)
  cos_lat = np.cos(lat_rad)

  dp = p_half.diff(level_dim)  # layer thickness, aligned with `level_dim` centers
  layer_mid = 0.5 * (
      p_half.isel({level_dim: slice(None, -1)}).values
      + p_half.isel({level_dim: slice(1, None)}).values
  )
  in_forced_layer = layer_mid <= p_forcing_top
  dp = dp.where(xr.DataArray(in_forced_layer, dims=[level_dim]), 0.0)

  weight = dp / gravity * cos_lat
  numerator = (eddy_accel**2 * weight).sum([level_dim, lat_dim])
  denominator = weight.sum([level_dim, lat_dim])
  return float(np.sqrt(numerator / denominator))


def meridional_streamfunction(
    v_bar: xr.DataArray,
    p_full: np.ndarray,
    level_dim: str = 'level',
) -> xr.DataArray:
  """Mean-meridional overturning streamfunction `psi`, defined (as in the
  paper) by `[v] = -d(psi)/dp`, integrated top-down from `psi(p_top) = 0`,
  via the cumulative trapezoidal rule -- returned on the *same* level
  coordinate as the input (so it plots directly against `v_bar`'s own grid),
  rather than on the half-levels the integration technically lives on.

  `v_bar`: zonal- (and usually time-) mean meridional wind, with `level_dim`
  as its leading dimension (any other dims, e.g. `lat`, are carried through
  unchanged).
  `p_full`: 1D array of pressures at the same levels as `v_bar`'s
  `level_dim`, sorted ascending (top to bottom). For a sigma-coordinate
  model, pass `sigma * ps_reference` (a single representative surface
  pressure, e.g. the global-mean `ps`) -- the paper's own streamfunction is
  a qualitative circulation diagnostic, not a precise mass-transport
  calculation, so this approximation is standard.

  Positive `psi` corresponds to clockwise overturning in a (lat, p) plot
  with pressure increasing downward, matching the paper's sign convention
  (their Fig. 9 caption: "solid lines imply the overturning is clockwise").
  """
  p_full = np.asarray(p_full)
  if not np.all(np.diff(p_full) > 0):
    raise ValueError('p_full must be sorted ascending (top to bottom)')

  v_vals = v_bar.transpose(level_dim, ...).values
  dp = np.diff(p_full)
  v_mid = 0.5 * (v_vals[:-1] + v_vals[1:])
  increments = -v_mid * dp.reshape([-1] + [1] * (v_vals.ndim - 1))
  psi_at_bottom_of_each_layer = np.cumsum(increments, axis=0)
  psi = np.concatenate(
      [np.zeros_like(psi_at_bottom_of_each_layer[:1]), psi_at_bottom_of_each_layer],
      axis=0,
  )
  return xr.DataArray(psi, dims=v_bar.transpose(level_dim, ...).dims,
                       coords=v_bar.transpose(level_dim, ...).coords)


def rhines_scale(
    u_rms: float,
    lat: float,
    omega: float,
    radius: float,
    lat_in_degrees: bool = True,
) -> float:
  """Rhines scale `pi * sqrt(2U/beta)`, `beta = 2*omega*cos(lat)/radius`.

  `u_rms`: characteristic (RMS) jet speed [m/s].
  `lat`: latitude at which to evaluate `beta` [deg or rad, see
  `lat_in_degrees`].
  """
  lat_rad = np.deg2rad(lat) if lat_in_degrees else lat
  beta = 2 * omega * np.cos(lat_rad) / radius
  return float(np.pi * np.sqrt(2 * u_rms / beta))
