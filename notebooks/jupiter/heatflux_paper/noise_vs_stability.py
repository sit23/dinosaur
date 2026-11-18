"""Grid-scale zeta (n >= 70) rms by latitude at ~1 bar vs static stability dln(theta)/dln(p) (zonal-time mean, levels around ~1 bar).
python noise_vs_stability.py RUN_DIR [N_FILES]"""
import glob, sys, numpy as np, xarray as xr, dinosaur
run = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
g = dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=85, gaussian_nodes=64); _, n = g.modal_axes
fs = sorted(glob.glob(f'{run}/*_chunk_*.nc'))[-N:]
acc = 0; st = 0; m = 0
for f in fs:
  ds = xr.open_dataset(f).isel(time=-1)
  b = np.asarray(ds.attrs['boundaries']); sig = np.r_[b[1] / np.e, (b[2:] - b[1:-1]) / np.log(b[2:] / b[1:-1])]
  k = int(np.argmin(abs(sig * 3 - 1.0)))
  z = ds.vorticity.isel(level=k).transpose('lon', 'lat').values.astype(float)
  zh = np.asarray(g.to_nodal(np.asarray(g.to_modal(z)) * (n >= 70)))
  acc = acc + (zh ** 2).mean(0)
  T = ds.temperature.mean('lon').transpose('level', 'lat').values; th = T * sig[:, None] ** -0.3034
  st = st + np.log(th[k - 2] / th[k + 2]) / np.log(sig[k + 2] / sig[k - 2]); m += 1   # -dln(theta)/dln(p), >0 stable
lat = ds.lat.values
print(f'{run.split("/")[-1]}: level {k} (~{sig[k]*3:.2f} bar), {m} snapshots')
print(' lat   rms zeta(n>=70) 1e-6/s   -dlnth/dlnp')
for i in np.where(lat > 0)[0][::3]:
  print(f'{lat[i]:5.1f}   {1e6*np.sqrt(acc[i]/m):8.3f}   {st[i]/m:9.4f}')
