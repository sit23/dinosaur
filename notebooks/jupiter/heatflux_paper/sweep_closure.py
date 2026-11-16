"""Global energy closure per sweep run in three 1000-d windows of the last 3000 d (every 2nd chunk):
global-mean TOA net down (ASR - OLR), column heating (= TOA + F_int, F_int global mean 5.7), and mass-weighted deep T,
plus a coarse deep-T time series over the whole run for an e-folding fit."""
import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, xarray as xr
import aht_dinosaur as ad
S = '/disca/share/sit204/dinosaur_runs'
d = sys.argv[1]
fs = sorted(glob.glob(f'{S}/smallJ_t85_validated_del_flux_{d}_sweep/*_chunk_*.nc'))
pl = ad.Planet(kappa=0.3034, cp=3750 / 0.3034, del_flux=float(d))
out = []
for i0 in (140, 160, 180):
  r = ad.transports(ad.accumulate(fs[i0:i0 + 20:2], pl), pl)['closure']
  out.append(r)
ser = []
for f in fs[::10] + [fs[-1]]:
  x = xr.open_dataset(f); lat = x.lat.values; w = np.cos(np.deg2rad(lat)); b = np.asarray(x.attrs['boundaries']); ds_ = np.diff(b)
  Tz = x.temperature.isel(time=-1).mean('lon').transpose('level', 'lat').values; gm = (Tz * w).sum(1) / w.sum()
  ser.append((float(x.time[-1]), float((gm[-12:] * ds_[-12:]).sum() / ds_[-12:].sum())))
t, T = np.array(ser).T
print(f'del_flux {d:>3}: ' + ' | '.join(f'd{c["days"][0]:.0f}-{c["days"][1]:.0f}: TOA net {c["global_toa_net"]:+.3f}, heating {c["global_column_heating"]:+.3f}, storage {c["global_storage"]:+.3f}' for c in out))
print(f'   deep T (bottom 12 levels) series: ' + ' '.join(f'{a:.0f}:{b:.2f}' for a, b in zip(t[::4], T[::4])) + f' ... {t[-1]:.0f}:{T[-1]:.2f}')
np.save(os.path.join(os.environ.get('OUT', '.'), f'deepT_{d}.npy'), np.array(ser))
