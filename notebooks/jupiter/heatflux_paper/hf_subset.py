"""Subset high-frequency full-state chunks as they appear: keep vorticity, u, v at ~1 bar and ~0.5 bar poleward of 50 deg
(both hemispheres) plus global vorticity at ~1 bar; write *_hf.nc and DELETE the full chunk only after the subset is verified.
python hf_subset.py RUN_DIR DONE_FLAG   (loops until DONE_FLAG exists and no chunks remain)"""
import glob, os, sys, time
import numpy as np, xarray as xr
run, flag = sys.argv[1], sys.argv[2]
P0 = 3.0  # bar
while True:
  fs = sorted(f for f in glob.glob(os.path.join(run, '*_chunk_*.nc')) if not f.endswith('_hf.nc'))
  done = os.path.exists(flag)
  # the newest chunk may still be being written unless the run is done
  todo = fs if done else fs[:-1]
  for f in todo:
    ds = xr.open_dataset(f)
    sig = ds.level.values
    k1, k05 = int(np.argmin(abs(sig * P0 - 1.0))), int(np.argmin(abs(sig * P0 - 0.5)))
    pol = abs(ds.lat) >= 50
    out = xr.Dataset({
        'vorticity_polar': ds.vorticity.isel(level=[k05, k1]).sel(lat=pol),
        'u_polar': ds.u.isel(level=[k05, k1]).sel(lat=pol),
        'v_polar': ds.v.isel(level=[k05, k1]).sel(lat=pol),
        'vorticity_1bar_global': ds.vorticity.isel(level=k1),
        'surface_pressure': ds.surface_pressure,
    }).astype('float32')
    out.attrs.update(ds.attrs); out.attrs['levels_bar'] = f'{sig[k05] * P0:.3f}, {sig[k1] * P0:.3f}'
    tmp = f[:-3] + '_hf.nc.tmp'; out.to_netcdf(tmp); ds.close()
    chk = xr.open_dataset(tmp)
    ok = chk.sizes['time'] == out.sizes['time'] and bool(np.isfinite(chk.vorticity_1bar_global).all())
    chk.close()
    if ok:
      os.replace(tmp, f[:-3] + '_hf.nc'); os.remove(f); print('subset', os.path.basename(f), flush=True)
    else:
      print('SUBSET CHECK FAILED, kept', f, flush=True)
  if done and not [f for f in glob.glob(os.path.join(run, '*_chunk_*.nc')) if not f.endswith('_hf.nc')]:
    break
  time.sleep(120)
