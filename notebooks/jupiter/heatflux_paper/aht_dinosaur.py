"""Atmospheric heat transport (AHT) diagnostics for dinosaur grey-radiation runs.

Plain-netCDF in, plain arrays out (model-agnostic apart from the reader), so the
same terms can be computed for an Isca twin.

Direct transport, of dry static energy h = cp T + Phi (+ optionally KE) on
sigma levels, from the saved INSTANTANEOUS snapshots. Layer mass
dp = ps * dsigma. Follows the aht stream's Isca C1 method (c1_analysis.py):
  mass-weighted window means  x_hat = mean(x dp) / mean(dp)
  total = [ mean(v h dp) ] / g                       (per lon, zonally averaged)
  mean flow  = [ v_hat h_hat dp_bar ] / g
  TE  (transient eddies)  = total - mean flow        (exact, no sub-sample loss
                                                      beyond snapshot sampling)
  SE  (stationary eddies) = [ v_hat* h_hat* dp_bar ] / g,  * = zonal deviation
  MMC (mean meridional)   = mean flow - SE, minus the zonal-mean column mass
                            flux correction [mv] * [col_h] (aht convention: the
                            mass correction stays in MMC)
Northward transport T(lat) = 2 pi a cos(lat) * zonal-mean column flux, in W.

Implied ("TOA-derived") transport: with dinosaur's `upward_lw_bc` internal-flux
method and zero bottom albedo, the net upward radiative flux at the bottom
boundary is exactly F_int, so column heating = TOA net downward + F_int(lat).
TOA fluxes are recomputed offline from each snapshot's T and ps with the
model's own grey-radiation functions (identical physics). Integrated from the
South Pole with Gaussian weights; the global-mean residual (storage + numerical
sinks) is reported, then removed (spread uniformly by area) for the curve.
"""

import glob
import os
import sys

import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from dinosaur import grey_radiation as gr  # noqa: E402
from dinosaur import primitive_equations as pe  # noqa: E402
from dinosaur import sigma_coordinates as sc  # noqa: E402

SIGMA_SB = 5.670374e-8


class Planet:
  """Constants of the run (SI). Defaults: small-Jupiter T85 validation runs."""

  def __init__(self, radius=25559e3, g=7.77, kappa=0.29, cp=13000.0, p0=3e5,
               solar=50.7, sw_tau_0=3.0, sw_tau_exp=1.0, lw_tau_0=80.0, lw_tau_exp=2.0,
               ssa=0.8, back_scatter=0.398, flux_int=5.7, del_flux=0.0):
    self.__dict__.update(locals()); del self.__dict__['self']
    self.R = kappa * cp
    ga = 1 - 2 * back_scatter
    s1, s2 = np.sqrt(1 - ga * ssa), np.sqrt(1 - ssa)
    self.scat_alb = (s1 - s2) / (s1 + s2)
    self.ga_asym = 2 * s2 * s1

  def f_int(self, lat_rad):
    """Internal flux profile (W/m2): Isca's delta_int_flux Legendre-P2 form."""
    prof = gr.legendre_p2_internal_flux(self.flux_int, self.del_flux)
    return np.asarray(prof(lat_rad), float) * np.ones_like(lat_rad)


def toa_net_down(T, ps, bounds, lat_rad, pl):
  """Net downward radiative flux at TOA (W/m2), T (level, lon, lat) in K, ps (lon, lat) in Pa."""
  p_half = bounds[:, None, None] * ps[None]
  ins = pl.solar / np.pi * np.cos(lat_rad)[None, :]
  sw_down = np.asarray(gr.shortwave_down_flux(p_half, ins, pl.sw_tau_0, pl.sw_tau_exp, pl.p0,
                                              pl.scat_alb, pl.ga_asym))
  dtrans = np.asarray(gr.longwave_dtrans(gr.longwave_tau(p_half, pl.lw_tau_0, pl.lw_tau_exp, pl.p0)))
  _, lw_up = gr.longwave_fluxes(SIGMA_SB * T**4, dtrans, sw_down[-1], 0.0,
                                internal_flux=pl.f_int(lat_rad)[None, :])
  return sw_down[0] - np.asarray(lw_up)[0]


def accumulate(files, pl, include_ke=True):
  """Sums over all snapshots in `files` (time, level, lon, lat chunks)."""
  acc, n = {}, 0
  G = None
  for f in files:
    ds = xr.open_dataset(f)
    bounds = np.asarray(ds.attrs['boundaries'], float)
    if G is None:
      coords_v = sc.SigmaCoordinates(bounds)
      G = pe.get_geopotential_weights_sigma(coords_v, pl.R)  # Phi = G @ T, Phi_bottom = 0
      dsig = np.diff(bounds)
      lat_rad = np.deg2rad(ds.lat.values)
    for it in range(ds.sizes['time']):
      s = ds.isel(time=it)
      T = s['temperature'].transpose('level', 'lon', 'lat').values.astype(float)
      u = s['u'].transpose('level', 'lon', 'lat').values.astype(float)
      v = s['v'].transpose('level', 'lon', 'lat').values.astype(float)
      ps = s['surface_pressure'].transpose('lon', 'lat').values.astype(float)
      phi = np.einsum('jk,klm->jlm', G, T)
      h = pl.cp * T + phi + (0.5 * (u**2 + v**2) if include_ke else 0.0)
      dp = dsig[:, None, None] * ps[None]
      terms = dict(dp=dp, vdp=v * dp, hdp=h * dp, vhdp=v * h * dp,
                   toa=toa_net_down(T, ps, bounds, lat_rad, pl),
                   colE=(h * dp).sum(0) / pl.g)
      for k, x in terms.items():
        acc[k] = acc.get(k, 0.0) + x
      if n == 0:
        acc['colE_first'] = terms['colE']
      acc['colE_last'] = terms['colE']
      n += 1
    t_last = float(ds.time.values[-1])
    if n and 'day_first' not in acc:
      acc['day_first'] = float(ds.time.values[0])
    ds.close()
  acc['n'], acc['day_last'], acc['lat'] = n, t_last, np.rad2deg(lat_rad)
  return acc


def gauss_weights(lat_deg):
  w = np.polynomial.legendre.leggauss(len(lat_deg))[1]  # sum 2, ordered S->N
  return w if lat_deg[0] < lat_deg[-1] else w[::-1]


def transports(acc, pl):
  """Northward transports (PW) at the Gaussian latitudes, and closure numbers."""
  n, lat = acc['n'], acc['lat']
  m = {k: acc[k] / n for k in ('dp', 'vdp', 'hdp', 'vhdp', 'toa')}
  dpm = m['dp']
  vh, hh = m['vdp'] / dpm, m['hdp'] / dpm
  g, a = pl.g, pl.radius
  zm = lambda x: x.mean(0)  # over lon (axis 0 of (lon, lat) column fields)
  col = lambda x: x.sum(0) / g  # over level
  F_tot = zm(col(m['vhdp']))
  F_mean = zm(col(vh * hh * dpm))
  zd = lambda x: x - x.mean(1, keepdims=True)  # (level, lon, lat): lon is axis 1
  F_se = zm(col(zd(vh) * zd(hh) * dpm))
  mv = zm(col(m['vdp']))
  col_h = zm(col(m['hdp'])) / zm(col(dpm))
  circ = 2 * np.pi * a * np.cos(np.deg2rad(lat)) / 1e15
  out = dict(lat=lat, total_raw=F_tot * circ, total=(F_tot - mv * col_h) * circ,
             TE=(F_tot - F_mean) * circ, SE=F_se * circ,
             MMC=(F_mean - F_se - mv * col_h) * circ, mass_corr=-mv * col_h * circ)
  # implied, from column heating = TOA net down + F_int
  w = gauss_weights(lat)
  Q = zm(m['toa']) + pl.f_int(np.deg2rad(lat))
  resid = float((Q * w).sum() / w.sum())
  area = 2 * np.pi * a**2 * w  # area of each latitude band (sum = 4 pi a^2)
  cum = np.cumsum((Q - resid) * area) - 0.5 * (Q - resid) * area
  out['implied'] = cum / 1e15
  storage = (acc['colE_last'] - acc['colE_first']).mean(0) / ((acc['day_last'] - acc['day_first']) * 86400 or np.nan)
  out['closure'] = dict(global_toa_net=float((zm(m['toa']) * w).sum() / w.sum()),
                        global_column_heating=resid,
                        global_storage=float((storage * w).sum() / w.sum()),
                        n_snapshots=n, days=(acc['day_first'], acc['day_last']))
  return out


def run_files(run_dir, lo_day=None, hi_day=None):
  fs = sorted(glob.glob(os.path.join(run_dir, '*_chunk_*.nc')))
  keep = []
  for f in fs:
    d = xr.open_dataset(f); t0, t1 = float(d.time.values[0]), float(d.time.values[-1]); d.close()
    if (lo_day is None or t0 >= lo_day) and (hi_day is None or t1 <= hi_day):
      keep.append(f)
  return keep


def summary(out, label=''):
  lat = out['lat']; c = out['closure']
  print(f'{label}: {c["n_snapshots"]} snapshots, days {c["days"][0]:.0f}-{c["days"][1]:.0f}; '
        f'global TOA net {c["global_toa_net"]:+.3f} W/m2, column heating {c["global_column_heating"]:+.3f}, '
        f'storage {c["global_storage"]:+.3f}')
  dec = out['MMC'] + out['SE'] + out['TE'] - out['total']
  print(f'  decomposition residual max |MMC+SE+TE-total| = {np.abs(dec).max():.2e} PW')
  for k in ('implied', 'total', 'MMC', 'SE', 'TE', 'mass_corr'):
    x = out[k]; jn, js = np.argmax(x), np.argmin(x)
    print(f'  {k:9s} N max {x[jn]:7.3f} PW at {lat[jn]:5.1f}   S min {x[js]:7.3f} PW at {lat[js]:5.1f}')
  r = out['total'] - out['implied']
  print(f'  direct - implied: RMS {np.sqrt(np.mean(r**2)):.3f} PW, max |.| {np.abs(r).max():.3f} PW '
        f'(peak implied {np.abs(out["implied"]).max():.3f})')


if __name__ == '__main__':
  # python aht_dinosaur.py RUN_DIR [LO_DAY HI_DAY] [--split]
  run_dir = sys.argv[1]
  lo = float(sys.argv[2]) if len(sys.argv) > 2 else None
  hi = float(sys.argv[3]) if len(sys.argv) > 3 else None
  pl = Planet()
  files = run_files(run_dir, lo, hi)
  res = transports(accumulate(files, pl), pl)
  summary(res, os.path.basename(run_dir.rstrip('/')))
  np.savez(os.path.join(os.environ.get('AHT_OUT', '.'), os.path.basename(run_dir.rstrip('/')) + f'_aht_{lo}_{hi}.npz'),
           **{k: v for k, v in res.items() if k != 'closure'})
  if '--split' in sys.argv and lo is not None and hi is not None:
    mid = 0.5 * (lo + hi)
    for a_, b_ in ((lo, mid), (mid, hi)):
      summary(transports(accumulate(run_files(run_dir, a_, b_), pl), pl), f'  half {a_:.0f}-{b_:.0f}')
