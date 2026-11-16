"""Drift check for the del_flux sweep: 1000-d means of KE and mass-weighted deep T (p > 0.5 bar) and upper T over the last 3000 d."""
import glob, sys, numpy as np, xarray as xr
S = '/disca/share/sit204/dinosaur_runs'
def lm(b):
  pc = np.empty(len(b) - 1); pc[0] = b[1] / np.e; pc[1:] = (b[2:] - b[1:-1]) / np.log(b[2:] / b[1:-1]); return pc
for d in ['0', '-8', '-4', '4', '8']:
  fs = sorted(glob.glob(f'{S}/smallJ_t85_validated_del_flux_{d}_sweep/*_chunk_*.nc'))
  out = []
  for i0 in (140, 160, 180):
    ds = xr.open_mfdataset(fs[i0:i0 + 20], combine='by_coords')
    lat = ds.lat.values; w = np.cos(np.deg2rad(lat)); b = np.asarray(ds.attrs['boundaries']); dsig = np.diff(b)
    p = lm(b) * 3e5
    Tz = ds.temperature.mean(['time', 'lon']).transpose('level', 'lat').values
    gm = (Tz * w).sum(1) / w.sum()
    deep = (gm[p > 5e4] * dsig[p > 5e4]).sum() / dsig[p > 5e4].sum()
    up = gm[(p < 5e4) & (p > 1.6e4)].mean()
    ke = float(ds.total_kinetic_energy.mean())
    out.append((ke, deep, up, bool(np.isnan(ds.u.isel(time=-1)).any())))
  print(f'del_flux {d:>3}: KE ' + ' '.join(f'{x[0]:.4g}' for x in out) + '  deepT ' + ' '.join(f'{x[1]:.2f}' for x in out)
        + '  upperT ' + ' '.join(f'{x[2]:.2f}' for x in out) + f'  nan {any(x[3] for x in out)}'
        + f'  | dKE {100 * (out[2][0] - out[0][0]) / out[0][0]:+.1f}%/2000d  ddeepT {out[2][1] - out[0][1]:+.2f} K/2000d')
