"""Time series of pole-row (and 3rd-row) eddy u variance at ~1 bar, per snapshot. Usage: RUN_DIR START END"""
import glob, sys, numpy as np, xarray as xr
run, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
fs = sorted(glob.glob(f'{run}/*_chunk_*.nc'))[a:b]
out = []
for f in fs:
  ds = xr.open_dataset(f); bb = np.asarray(ds.attrs['boundaries'])
  pc = np.r_[bb[1] / np.e, (bb[2:] - bb[1:-1]) / np.log(bb[2:] / bb[1:-1])] * 3e5; k = int(np.argmin(abs(pc - 1e5)))
  u = ds.u.isel(level=k).transpose('time', 'lon', 'lat').values; v = ds.v.isel(level=k).transpose('time', 'lon', 'lat').values
  e = 0.5 * ((u - u.mean(1, keepdims=True))**2 + (v - v.mean(1, keepdims=True))**2).mean(1)  # [time, lat]
  out.append(np.c_[ds.time.values, e[:, -1], e[:, -3], e[:, 0]])
o = np.concatenate(out); t, pn, r3, ps = o.T
print(f'{run.split("/")[-1]} days {t[0]:.0f}-{t[-1]:.0f}, {len(t)} snapshots. NH pole-row EKE: median {np.median(pn):.1f}, 90th pct {np.percentile(pn, 90):.1f}, max {pn.max():.0f}, mean {pn.mean():.1f}; fraction of time > 10: {(pn > 10).mean():.2f}')
print(f'   SH pole row mean {ps.mean():.1f} median {np.median(ps):.1f};  NH 3rd row mean {r3.mean():.1f} median {np.median(r3):.1f}')
big = t[pn > np.percentile(pn, 95)]; print('   top-5% days:', np.round(big[:12]).astype(int))
