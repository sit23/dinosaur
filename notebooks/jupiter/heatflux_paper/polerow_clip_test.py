"""(C) item 4, test 1: is the pole-row u,v spike an output artefact?
Saved u,v come from vor_div_to_uv_nodal(clip=True) (jupiter_gcm_utils.trajectory_to_xarray); the dynamics use clip=False.
Rebuild u,v from the saved zeta, delta both ways and compare EKE by latitude row at ~1 bar.
python polerow_clip_test.py RUN_DIR TRUNC [N_FILES]"""
import glob, sys
import numpy as np, xarray as xr
import dinosaur
run, L = sys.argv[1], int(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 10
grid = dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=L, gaussian_nodes={85: 64, 170: 128}[L])
a = 25559e3
fs = sorted(glob.glob(f'{run}/*_chunk_*.nc'))[-N:]
def eke(u, v): return (0.5 * ((u - u.mean(0))**2 + (v - v.mean(0))**2)).mean(0)   # [lon, lat] -> lat
acc = {k: 0 for k in ['saved', 'clipT', 'clipF', 'umT', 'umF']}; n = 0; maxdiff = 0
for f in fs:
  ds = xr.open_dataset(f); p = ds.level.values
  b = np.asarray(ds.attrs['boundaries']); pc = np.r_[b[1] / np.e, (b[2:] - b[1:-1]) / np.log(b[2:] / b[1:-1])] * 3e5
  k = int(np.argmin(abs(pc - 1e5)))
  for t in range(0, ds.sizes['time'], max(1, ds.sizes['time'] // 2)):
    s = ds.isel(time=t, level=k)
    z = grid.to_modal(s.vorticity.transpose('lon', 'lat').values.astype(np.float64))
    d = grid.to_modal(s.divergence.transpose('lon', 'lat').values.astype(np.float64))
    us, vs = s.u.transpose('lon', 'lat').values, s.v.transpose('lon', 'lat').values
    uT, vT = [np.asarray(x) * a for x in dinosaur.spherical_harmonic.vor_div_to_uv_nodal(grid, z, d, clip=True)]
    uF, vF = [np.asarray(x) * a for x in dinosaur.spherical_harmonic.vor_div_to_uv_nodal(grid, z, d, clip=False)]
    maxdiff = max(maxdiff, float(abs(uT - us).max()))
    acc['saved'] = acc['saved'] + eke(us, vs); acc['clipT'] = acc['clipT'] + eke(uT, vT); acc['clipF'] = acc['clipF'] + eke(uF, vF); acc['umT'] = acc['umT'] + uT.mean(0); acc['umF'] = acc['umF'] + uF.mean(0); n += 1
lat = ds.lat.values
print(f'{run.rstrip("/").split("/")[-1]} T{L}: {n} snapshots, level {k} (~{pc[k]/1e5:.2f} bar); max|u_clipT - u_saved| = {maxdiff:.3g} m/s')
print(' lat   EKE clip=True  clip=False  ratio   [u] clip=True  clip=False  (NH, 40N to pole)')
for i in np.where(lat > 40)[0]:
  print(f'{lat[i]:5.1f}  {acc["clipT"][i]/n:9.3f}  {acc["clipF"][i]/n:9.3f}  {acc["clipT"][i]/acc["clipF"][i]:5.2f}   {acc["umT"][i]/n:8.3f}  {acc["umF"][i]/n:8.3f}')
c = (lat > 70) & (lat < 85); w = np.cos(np.deg2rad(lat[c]))
print(f'polar cap 70-85N EKE: clip=True {(acc["clipT"][c]*w).sum()/w.sum()/n:.3f}  clip=False {(acc["clipF"][c]*w).sum()/w.sum()/n:.3f}')
