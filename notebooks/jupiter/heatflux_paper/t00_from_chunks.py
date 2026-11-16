"""Exact (Gauss-quadrature) global-mean T per level vs time from saved chunk files, and the
same with cos(lat) weights (as sweep_drift.py). Usage: del_flux [chunk_start chunk_end]"""
import glob, sys, numpy as np, xarray as xr, scipy.special as sp
d = sys.argv[1]; a, b = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 200)
fs = sorted(glob.glob(f'/disca/share/sit204/dinosaur_runs/smallJ_t85_validated_del_flux_{d}_sweep/*_chunk_*.nc'))[a:b]
G, C, t = [], [], []
for f in fs:
  ds = xr.open_dataset(f)
  T = ds.temperature.transpose('time', 'level', 'lon', 'lat').values.astype(np.float64)
  lat = ds.lat.values; x, gw = sp.roots_legendre(len(lat)); gw = gw[np.argsort(x)] if lat[0] < lat[-1] else gw
  cw = np.cos(np.deg2rad(lat))
  G.append((T.mean(2) * gw).sum(-1) / gw.sum()); C.append((T.mean(2) * cw).sum(-1) / cw.sum()); t.append(ds.time.values)
G, C = np.concatenate(G), np.concatenate(C); t = np.concatenate(t)
for k in (0, 10, 20, 30, 35, 39):
  dG = np.diff(G[:, k])
  print(f'lev {k:2d}: Gauss-mean first {G[0,k]:.5f} last {G[-1,k]:.5f} change {G[-1,k]-G[0,k]:+.5f} K; '
        f'snapshots with |change|>1e-4 K: {(np.abs(dG) > 1e-4).sum()}/{len(dG)};  cos-mean change {C[-1,k]-C[0,k]:+.5f} K')
np.savez(f'/disca/share/sit204/dinosaur_runs/t00_series_df{d}.npz', G=G, C=C, t=t)
