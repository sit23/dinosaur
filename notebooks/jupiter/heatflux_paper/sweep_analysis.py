"""del_flux sweep analysis over the last 3000 d (every 2nd chunk): KE, jets, eddy heat flux, polar T, F_int check, AHT."""
import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, xarray as xr
import aht_dinosaur as ad
S = '/disca/share/sit204/dinosaur_runs'
def lm(b):
  pc = np.empty(len(b) - 1); pc[0] = b[1] / np.e; pc[1:] = (b[2:] - b[1:-1]) / np.log(b[2:] / b[1:-1]); return pc
res = {}
for d in ['-8', '-4', '0', '4', '8']:
  fs = sorted(glob.glob(f'{S}/smallJ_t85_validated_del_flux_{d}_sweep/*_chunk_*.nc'))[140:200:2]
  ds = xr.open_mfdataset(fs, combine='by_coords'); lat = ds.lat.values; w = np.cos(np.deg2rad(lat))
  p = lm(np.asarray(ds.attrs['boundaries'])) * 3e5; k1 = int(np.argmin(abs(p - 1e5)))
  u, v, T = ds.u, ds.v, ds.temperature
  um, vm, Tm = (x.mean(['time', 'lon']).transpose('level', 'lat').values for x in (u, v, T))
  vT = (v * T).mean(['time', 'lon']).transpose('level', 'lat').values - vm * Tm
  eke = (0.5 * ((u - u.mean('lon'))**2 + (v - v.mean('lon'))**2)).mean(['time', 'lon']).transpose('level', 'lat').values
  ke = float(((0.5 * (u**2 + v**2)).mean(['time', 'lon', 'level']).values * w).sum() / w.sum())
  u1 = um[k1]; n = lat > 0
  # jets: local maxima of 1-bar u > 3 m/s in NH
  jets = [round(float(lat[i]), 1) for i in range(1, len(lat) - 1) if lat[i] > 0 and u1[i] > 3 and u1[i] >= u1[i - 1] and u1[i] >= u1[i + 1]]
  pol = lat > 70; ek1 = eke[k1]
  Tp = Tm[k1]; eq = int(np.argmin(abs(lat)))
  print(f'del_flux {d:>3}: KE {ke:6.1f}  u_eq {u1[eq]:6.1f}  NH 1-bar jets (lat) {jets}  max u {u1[n].max():5.1f}@{lat[n][u1[n].argmax()]:.0f}'
        f'  EKE 1bar eq/40/75/88: {ek1[eq]:.0f}/{ek1[np.argmin(abs(lat-40))]:.0f}/{ek1[np.argmin(abs(lat-75))]:.0f}/{ek1[-1]:.0f}'
        f'  T 1bar eq-pole {Tp[eq] - Tp[-1]:+.1f} K  vT 1bar peak {vT[k1, n].max():.1f}@{lat[n][vT[k1, n].argmax()]:.0f}', flush=True)
  pl = ad.Planet(kappa=0.3034, cp=3750 / 0.3034, del_flux=float(d))
  acc = ad.accumulate(fs, pl); r = ad.transports(acc, pl)
  toa = acc['toa'] / acc['n']; toa_zm = toa.mean(0)
  fint = pl.f_int(np.deg2rad(lat))
  print(f'      F_int eq/pole {fint[eq]:.2f}/{fint[-1]:.2f} W/m2;  TOA net down eq/pole {toa_zm[eq]:+.2f}/{toa_zm[-1]:+.2f};  '
        f'AHT N max: total {r["total"].max():.2f} PW @{lat[r["total"].argmax()]:.0f}, implied {r["implied"].max():.2f}, MMC {r["MMC"][n].max():.2f}/{r["MMC"][n].min():.2f}, '
        f'TE {r["TE"].max():.2f} @{lat[r["TE"].argmax()]:.0f}, SE {abs(r["SE"]).max():.2f}; RMS(direct-implied) {np.sqrt(np.mean((r["total"]-r["implied"])**2)):.2f}', flush=True)
  res[d] = dict(lat=lat, u1=u1, ek1=ek1, Tp=Tp, total=r['total'], implied=r['implied'], TE=r['TE'], MMC=r['MMC'], SE=r['SE'], fint=fint)
np.savez(os.path.join(os.environ.get('OUT', '.'), 'sweep_summary.npz'), **{f'{d}_{k}': v for d, x in res.items() for k, v in x.items()})
