"""Latitude-by-latitude column energy budget for dinosaur runs: why direct AHT
differs from TOA-implied AHT.

Column energy E = sum((cp T + KE) dp)/g. Steady budget per latitude:
    div(F_direct) = Q_rad + Q_Tfilter + Q_KEfilter - dE/dt
Q_rad = TOA net down + F_int (the bottom closes exactly, see aht_dinosaur.py).
Q_Tfilter: heating by the per-field del^4 temperature filter (24 h), applied
every step in the model and absent from the radiation-only implied transport.
Q_KEfilter: kinetic-energy loss from the vorticity (del^4, 12 h) and divergence
(del^2, 2 h) filters, which is NOT returned as heat.
Both filter terms are computed exactly per snapshot as (filter(x) - x)/dt, the
same operation the model applies after each dt = 600 s step.

Integrating each source from the South Pole gives the transport it "implies".
If direct ~= implied(rad + filters - storage), the gap is closed.

python aht_budget.py RUN_DIR LO_DAY HI_DAY [EVERY]
"""

import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aht_dinosaur as ad  # noqa: E402
from dinosaur import spherical_harmonic as sh  # noqa: E402

DT = 600.0
FILTERS = dict(T=(24 * 3600.0, 2), vor=(12 * 3600.0, 2), div=(2 * 3600.0, 1))


def scaling(grid, tau, order):
  ev = grid.laplacian_eigenvalues
  return np.exp(-DT / (tau * abs(ev[-1]) ** order) * (-ev) ** order)


def main():
  run_dir, lo, hi = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
  every = int(sys.argv[4]) if len(sys.argv) > 4 else 5
  pl = ad.Planet(kappa=float(os.environ.get('KAPPA', 0.29)), cp=float(os.environ.get('CP', 13000.0)), del_flux=float(os.environ.get('DEL_FLUX', 0.0)))
  grid = sh.Grid.construct(max_wavenumber=85, gaussian_nodes=64)
  sc = {k: scaling(grid, *v) for k, v in FILTERS.items()}
  files = ad.run_files(run_dir, lo, hi)
  acc, n, uv_fac = {}, 0, None
  for f in files:
    ds = xr.open_dataset(f)
    bounds = np.asarray(ds.attrs['boundaries'], float); dsig = np.diff(bounds)
    lat = ds.lat.values
    for it in range(ds.sizes['time']):
      if (n_all := acc.get('_all', 0)) % every:
        acc['_all'] = n_all + 1; continue
      acc['_all'] = n_all + 1
      s = ds.isel(time=it)
      g3 = lambda k: s[k].transpose('level', 'lon', 'lat').values.astype(float)
      T, u, v, vor, div = (g3(k) for k in ('temperature', 'u', 'v', 'vorticity', 'divergence'))
      ps = s['surface_pressure'].transpose('lon', 'lat').values.astype(float)
      dp = dsig[:, None, None] * ps[None]
      col = lambda x: (x * dp).sum(0) / pl.g
      dT = np.asarray(grid.to_nodal((sc['T'] - 1) * grid.to_modal(T)))
      vm, dm = grid.to_modal(vor), grid.to_modal(div)
      u0, v0 = (np.asarray(x) for x in sh.vor_div_to_uv_nodal(grid, vm, dm))
      u1, v1 = (np.asarray(x) for x in sh.vor_div_to_uv_nodal(grid, sc['vor'] * vm, sc['div'] * dm))
      if uv_fac is None:  # saved vor/div are nondimensional: scale so u0 matches saved u
        uv_fac = float((u0 * u).sum() / (u0 * u0).sum())
        print(f'u from vor/div scale factor {uv_fac:.4g}; corr {np.corrcoef(u0.ravel(), u.ravel())[0, 1]:.6f}', flush=True)
      du, dv = (u1 - u0) * uv_fac, (v1 - v0) * uv_fac
      terms = dict(rad=ad.toa_net_down(T, ps, bounds, np.deg2rad(lat), pl) + pl.f_int(np.deg2rad(lat))[None, :],
                   Tfilt=col(pl.cp * dT) / DT,
                   KEfilt=col(u * du + v * dv + 0.5 * (du**2 + dv**2)) / DT)
      for k, x in terms.items():
        acc[k] = acc.get(k, 0.0) + x.mean(0)  # zonal mean
      n += 1
    ds.close()
  lat_rad = np.deg2rad(lat)
  w = ad.gauss_weights(lat)
  area = 2 * np.pi * pl.radius**2 * w
  print(f'{run_dir}: {n} snapshots (every {every}th) in days {lo:.0f}-{hi:.0f}')
  imp = {}
  for k in ('rad', 'Tfilt', 'KEfilt'):
    q = acc[k] / n
    gm = float((q * w).sum() / w.sum())
    imp[k] = (np.cumsum(q * area) - 0.5 * q * area) / 1e15
    print(f'  {k:7s} global mean {gm:+.4f} W/m2; implied transport N max {imp[k].max():+.3f} PW at {lat[imp[k].argmax()]:.1f}, '
          f'|.| max {np.abs(imp[k]).max():.3f}')
  # compare with the direct transport from aht_dinosaur over the same window
  res = ad.transports(ad.accumulate(files, pl), pl)
  for k in ('rad', 'Tfilt', 'KEfilt'):  # remove global residual uniformly, as aht_dinosaur does for rad
    q = acc[k] / n; gm = float((q * w).sum() / w.sum())
    imp[k] = (np.cumsum((q - gm) * area) - 0.5 * (q - gm) * area) / 1e15
  combos = {'rad only': imp['rad'], 'rad+Tfilt': imp['rad'] + imp['Tfilt'],
            'rad+Tfilt+KEfilt': imp['rad'] + imp['Tfilt'] + imp['KEfilt']}
  for name, x in combos.items():
    r = res['total'] - x
    print(f'  direct - implied({name:16s}): RMS {np.sqrt(np.mean(r**2)):.3f} PW, max |.| {np.abs(r).max():.3f} PW')
  r = res['total_raw'] - combos['rad+Tfilt+KEfilt']
  print(f'  (no mass correction) direct_raw - implied(all): RMS {np.sqrt(np.mean(r**2)):.3f} PW, max |.| {np.abs(r).max():.3f}')
  for la in (15, 30, 36, 40, 50, 60):
    i = int(np.argmin(np.abs(lat - la)))
    print(f'  {lat[i]:5.1f}: direct {res["total"][i]:.3f}  rad {imp["rad"][i]:.3f}  Tfilt {imp["Tfilt"][i]:+.3f}  KEfilt {imp["KEfilt"][i]:+.3f}')


if __name__ == '__main__':
  main()
