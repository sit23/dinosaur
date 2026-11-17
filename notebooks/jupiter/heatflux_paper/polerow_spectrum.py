"""Pole-row EKE spike diagnosis: zonal power spectrum of eddy u,v and of zeta on the 3 pole-most rows at ~1 bar.
Usage: polerow_spectrum.py RUN_DIR [N_FILES]"""
import glob, sys, numpy as np, xarray as xr
run = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 5
fs = sorted(glob.glob(f'{run}/*_chunk_*.nc'))[-N:]
ds = xr.open_mfdataset(fs, combine='by_coords')
b = np.asarray(ds.attrs['boundaries']); pc = np.r_[b[1] / np.e, (b[2:] - b[1:-1]) / np.log(b[2:] / b[1:-1])] * 3e5
k = int(np.argmin(abs(pc - 1e5))); lat = ds.lat.values
rows = [len(lat) - i for i in range(1, 9)]
for name in ('u', 'vorticity'):
  x = ds[name].isel(level=k).transpose('time', 'lon', 'lat').values
  for r in rows:
    xp = x[:, :, r] - x[:, :, r].mean(1, keepdims=True)
    P = (abs(np.fft.rfft(xp, axis=1)) ** 2).mean(0); P = P / P.sum()
    m = np.arange(len(P)); lo, mid, hi = P[1:11].sum(), P[11:43].sum(), P[43:].sum()
    print(f'{name:9s} lat {lat[r]:5.1f}: var {xp.var():.3e}; power fraction m1-10 {lo:.2f}, m11-42 {mid:.2f}, m43+ {hi:.2f}; peak m {m[1:][P[1:].argmax()]}')
