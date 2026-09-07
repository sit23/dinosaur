"""Eady growth rate diagnostic, for the baroclinic-instability question raised
in results_log.ipynb and grey_radiation_results_log.ipynb (Stephen's notes,
2026-09-07): is the lack of eddy activity in some runs consistent with weak
baroclinic instability, or something else?

Standard Eady (1949) growth rate of the fastest-growing baroclinically
unstable mode:

  sigma_Eady = 0.31 * f * |du/dz| / N

where `f` is the Coriolis parameter, `du/dz` the vertical shear of the
zonal-mean zonal wind, and `N` the Brunt-Vaisala frequency -- see e.g.
Vallis (2017), "Atmospheric and Oceanic Fluid Dynamics", Sec. 9.4, or the
original two-layer/Charney-type result the 0.31 coefficient comes from
(Lindzen & Farrell 1980 give the same coefficient for the continuous Eady
problem). `1/sigma_Eady` is the e-folding *timescale* of the fastest-growing
mode -- the more commonly quoted number.

Like `lian_showman_diagnostics.py`, this is deliberately decoupled from any
one model's output conventions: plain `xarray.DataArray`s in, explicit
pressure-level arrays rather than assumed coordinate values, no
codebase-specific branching -- the same functions run on dinosaur (sigma
levels, converted to pressure) or Isca (native pressure levels) output.
"""

from __future__ import annotations

import numpy as np
import xarray as xr


def _lat_radians(lat: xr.DataArray, lat_in_degrees: bool) -> xr.DataArray:
  return np.deg2rad(lat) if lat_in_degrees else lat


def _as_midlevel_dataarray(
    values: np.ndarray, like: xr.DataArray, level_dim: str, p_mid: np.ndarray
) -> xr.DataArray:
  """Wraps a `(level_dim - 1, ...)` numpy array back into a DataArray, reusing
  `like`'s other dims/coords but replacing `level_dim` with `p_mid` values.
  """
  da = xr.DataArray(
      values, dims=like.transpose(level_dim, ...).dims,
      coords={
          k: v for k, v in like.transpose(level_dim, ...).coords.items()
          if k != level_dim
      },
  )
  return da.assign_coords({level_dim: p_mid})


def geopotential_height(
    temp: xr.DataArray,
    p: np.ndarray,
    gravity: float,
    gas_constant: float,
    level_dim: str = 'level',
) -> xr.DataArray:
  """Geopotential height `Z` via the hypsometric equation, integrated
  cumulatively from the top level (`Z=0` there) down to the surface.

  `temp`: temperature with `level_dim` among its dims (any other dims, e.g.
  `lat`, carried through). `p`: 1D array of pressure [Pa] at the same
  levels as `temp`'s `level_dim`, sorted ascending (top to bottom) -- same
  convention as `lian_showman_diagnostics.meridional_streamfunction`'s
  `p_full`.

  Layer thickness `dZ = -(R * T_mid / g) * ln(p_lower/p_upper)` (negative:
  `p` ascends top-to-bottom, so altitude *decreases* as `p` increases),
  using each layer's mean temperature. Only *differences* in `Z` are
  physically meaningful for the shear/stratification diagnostics below --
  the `Z=0` reference at the top level is arbitrary.
  """
  p = np.asarray(p)
  if not np.all(np.diff(p) > 0):
    raise ValueError('p must be sorted ascending (top to bottom)')

  t_vals = temp.transpose(level_dim, ...).values
  t_mid = 0.5 * (t_vals[:-1] + t_vals[1:])
  dlnp = np.diff(np.log(p)).reshape([-1] + [1] * (t_vals.ndim - 1))
  dz = -(gas_constant / gravity) * t_mid * dlnp
  z_at_bottom_of_layer = np.cumsum(dz, axis=0)
  z = np.concatenate(
      [np.zeros_like(z_at_bottom_of_layer[:1]), z_at_bottom_of_layer], axis=0
  )
  return xr.DataArray(
      z, dims=temp.transpose(level_dim, ...).dims,
      coords=temp.transpose(level_dim, ...).coords,
  )


def potential_temperature(
    temp: xr.DataArray,
    p: np.ndarray,
    gas_constant: float,
    cp: float,
    level_dim: str = 'level',
    p_ref: float = 1e5,
) -> xr.DataArray:
  """`theta = T * (p_ref/p)**(R/cp)`, broadcasting `p` along `level_dim`."""
  p = np.asarray(p)
  t_vals = temp.transpose(level_dim, ...).values
  factor = (p_ref / p) ** (gas_constant / cp)
  factor = factor.reshape([-1] + [1] * (t_vals.ndim - 1))
  return xr.DataArray(
      t_vals * factor, dims=temp.transpose(level_dim, ...).dims,
      coords=temp.transpose(level_dim, ...).coords,
  )


def eady_growth_rate(
    u_bar: xr.DataArray,
    temp_bar: xr.DataArray,
    p: np.ndarray,
    omega: float,
    gravity: float,
    gas_constant: float,
    cp: float,
    lat_dim: str = 'lat',
    level_dim: str = 'level',
    lat_in_degrees: bool = True,
    coefficient: float = 0.31,
    min_n_squared: float = 1e-12,
) -> xr.DataArray:
  """Eady growth rate `sigma = coefficient * f * |du/dz| / N` -- see module
  docstring for the formula and its source.

  `u_bar`, `temp_bar`: zonal-mean zonal wind / temperature, same
  `(level_dim, lat_dim, ...)` shape -- typically also time-mean, since this
  is a diagnostic of the *mean* state's baroclinic-instability potential,
  not an instantaneous-eddy quantity. `p`: 1D pressure [Pa] at the same
  levels as `level_dim`, ascending (top to bottom).

  `N` and `du/dz` are both evaluated at layer *midpoints* (between the
  input's levels, via `geopotential_height`'s hypsometric `Z`), so the
  result is one level shorter than the input along `level_dim` -- returned
  on a new `level_dim` coordinate (each layer's midpoint pressure) rather
  than reusing the input's level values, since this is a between-level
  quantity.

  `min_n_squared` floors `N^2` before taking its square root, guarding
  against a locally unstable/neutral layer (`N^2 <= 0`) producing a
  divide-by-zero or complex `N` -- Eady theory assumes stable
  stratification throughout; a genuinely unstable layer here means
  something else (convection) governs locally, not baroclinic instability,
  but a tiny positive floor keeps this diagnostic finite rather than
  raising for a partially-unstable column.

  Returns a DataArray with `level_dim` (layer midpoints) and whatever other
  dims `u_bar`/`temp_bar` had (typically just `lat_dim`), in units of 1/s.
  """
  p = np.asarray(p)
  p_mid = 0.5 * (p[:-1] + p[1:])

  z = geopotential_height(temp_bar, p, gravity, gas_constant, level_dim)
  theta = potential_temperature(temp_bar, p, gas_constant, cp, level_dim)

  z_vals = z.transpose(level_dim, ...).values
  u_vals = u_bar.transpose(level_dim, ...).values
  theta_vals = theta.transpose(level_dim, ...).values

  dz = np.diff(z_vals, axis=0)
  du_dz = np.diff(u_vals, axis=0) / dz
  dtheta_dz = np.diff(theta_vals, axis=0) / dz
  theta_mid = 0.5 * (theta_vals[:-1] + theta_vals[1:])

  n_squared = np.clip((gravity / theta_mid) * dtheta_dz, min_n_squared, None)
  n = np.sqrt(n_squared)

  du_dz_da = _as_midlevel_dataarray(du_dz, u_bar, level_dim, p_mid)
  n_da = _as_midlevel_dataarray(n, u_bar, level_dim, p_mid)

  lat_rad = _lat_radians(u_bar[lat_dim], lat_in_degrees)
  f = 2 * omega * np.sin(lat_rad)

  return coefficient * np.abs(f * du_dz_da) / n_da
