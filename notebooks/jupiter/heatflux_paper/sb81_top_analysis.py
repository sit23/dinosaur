"""Polar-top T (levels 0, 1; |lat| > 85) vs time for the sb81_top_test.py runs. python sb81_top_analysis.py OUTDIR"""
import glob, sys, numpy as np, xarray as xr
for d in sorted(glob.glob(sys.argv[1] + '/*_*')):
  fs = sorted(glob.glob(d + '/*_chunk_*.nc'))
  if not fs: print(f'{d.split("/")[-1]:20s} no output (crashed?)'); continue
  ds = xr.open_mfdataset(fs, combine='by_coords'); T = ds.temperature; pol = abs(ds.lat) > 85
  print(d.split('/')[-1])
  for t in range(0, ds.sizes['time'], 2):
    s = T.isel(time=t); r = [s.isel(level=k).where(pol).min().values for k in (0, 1)] + [s.isel(level=k).where(pol).max().values for k in (0, 1)]
    print(f'  day {float(ds.time[t]):5.2f}: polar T lev0 {float(r[0]):7.1f}-{float(r[2]):7.1f}  lev1 {float(r[1]):7.1f}-{float(r[3]):7.1f}  | global lev0 {float(s.isel(level=0).mean()):6.1f}  any NaN {bool(np.isnan(s.values).any())}')
