"""Key paper metrics for one run window, to compare the float32-deadband-fix branches with the sweep.
Usage: branch_compare.py RUN_DIR DEL_FLUX START END [STEP]   (chunk-index slice; 20 chunks = 1,000 d)
Prints KE, NH 1-bar jets, 1-bar EKE (eq/40/75/86 and pole row), polar-cap EKE (70-85N, pole rows excluded), AHT direct/implied,
global closure (TOA, column heating, storage), and exact (Gauss) global-mean T at a few levels plus its change across the window."""
import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, xarray as xr, scipy.special as sp
import aht_dinosaur as ad
run, d, a, b = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); st = int(sys.argv[5]) if len(sys.argv) > 5 else 2
fs = sorted(glob.glob(os.path.join(run, '*_chunk_*.nc')))[a:b:st]
def lm(bb):
  pc = np.empty(len(bb) - 1); pc[0] = bb[1] / np.e; pc[1:] = (bb[2:] - bb[1:-1]) / np.log(bb[2:] / bb[1:-1]); return pc
ds = xr.open_mfdataset(fs, combine='by_coords'); lat = ds.lat.values; w = np.cos(np.deg2rad(lat))
p = lm(np.asarray(ds.attrs['boundaries'])) * 3e5; k1 = int(np.argmin(abs(p - 1e5)))
u, v, T = ds.u, ds.v, ds.temperature
um = u.mean(['time', 'lon']).transpose('level', 'lat').values
eke = (0.5 * ((u - u.mean('lon'))**2 + (v - v.mean('lon'))**2)).mean(['time', 'lon']).transpose('level', 'lat').values
ke = float(((0.5 * (u**2 + v**2)).mean(['time', 'lon', 'level']).values * w).sum() / w.sum())
u1 = um[k1]; ek1 = eke[k1]; eq = int(np.argmin(abs(lat))); n = lat > 0
jets = [round(float(lat[i]), 1) for i in range(1, len(lat) - 1) if lat[i] > 0 and u1[i] > 3 and u1[i] >= u1[i - 1] and u1[i] >= u1[i + 1]]
cap = (lat > 70) & (lat < 85); ecap = float((ek1[cap] * w[cap]).sum() / w[cap].sum())
x, gw = sp.roots_legendre(len(lat)); gw = gw[np.argsort(x)]
Tg = (T.mean('lon').transpose('time', 'level', 'lat').values * gw).sum(-1) / gw.sum()   # [time, level]
pl = ad.Planet(kappa=0.3034, cp=3750 / 0.3034, del_flux=d)
acc = ad.accumulate(fs, pl); r = ad.transports(acc, pl); c = r['closure']
print(f'{os.path.basename(run.rstrip("/"))} chunks {a}:{b}:{st} (days {float(ds.time[0]):.0f}-{float(ds.time[-1]):.0f})')
print(f'  KE {ke:.2f}  u_eq {u1[eq]:.1f}  jets {jets}  EKE1bar eq/40/75/86/pole {ek1[eq]:.1f}/{ek1[np.argmin(abs(lat-40))]:.1f}/{ek1[np.argmin(abs(lat-75))]:.1f}/{ek1[np.argmin(abs(lat-86))]:.1f}/{ek1[-1]:.1f}  polar cap(70-85N) {ecap:.2f}')
print(f'  AHT N max direct {r["total"].max():.2f} PW @{lat[r["total"].argmax()]:.0f}, implied {r["implied"].max():.2f}, TE {r["TE"].max():.2f}; RMS(direct-implied) {np.sqrt(np.mean((r["total"]-r["implied"])**2)):.2f} PW')
print(f'  closure: TOA net {c["global_toa_net"]:+.3f}  column heating {c["global_column_heating"]:+.3f}  storage {c["global_storage"]:+.3f} W/m2')
lv = [0, 10, 20, 30, 35, 39]
print('  Gauss-mean T (K) lev ' + '  '.join(f'{k}:{Tg[:, k].mean():.3f} (Δ{Tg[-1, k] - Tg[0, k]:+.3f})' for k in lv))
