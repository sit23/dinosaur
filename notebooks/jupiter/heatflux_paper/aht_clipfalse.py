"""AHT direct vs implied with u, v rebuilt from the saved zeta, delta with clip=False (the saved u, v are clip=True).
python aht_clipfalse.py RUN_DIR DEL_FLUX START END [STEP]"""
import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, xarray as xr, dinosaur
import aht_dinosaur as ad
run, d, a, b = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); st = int(sys.argv[5]) if len(sys.argv) > 5 else 2
fs = sorted(glob.glob(os.path.join(run, '*_chunk_*.nc')))[a:b:st]
G = dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=85, gaussian_nodes=64); A = 25559e3
_open = xr.open_dataset
def open_clipfalse(f, *args, **kw):
  ds = _open(f, *args, **kw).load()
  z = ds.vorticity.transpose('time', 'level', 'lon', 'lat').values.astype(float)
  dv = ds.divergence.transpose('time', 'level', 'lon', 'lat').values.astype(float)
  u = np.empty_like(z); v = np.empty_like(z)
  for t in range(z.shape[0]):
    uu, vv = dinosaur.spherical_harmonic.vor_div_to_uv_nodal(G, G.to_modal(z[t]), G.to_modal(dv[t]), clip=False)
    u[t], v[t] = np.asarray(uu) * A, np.asarray(vv) * A
  dims = ('time', 'level', 'lon', 'lat')
  ds['u'] = (dims, u.astype(np.float32)); ds['v'] = (dims, v.astype(np.float32))
  return ds
pl = ad.Planet(kappa=0.3034, cp=3750 / 0.3034, del_flux=d)
for label, opener in (('clip=True (saved)', _open), ('clip=False', open_clipfalse)):
  ad.xr.open_dataset = opener
  r = ad.transports(ad.accumulate(fs, pl), pl); lat = r.get('lat', None)
  diff = r['total'] - r['implied']
  print(f'{os.path.basename(run)} {label}: AHT direct max {r["total"].max():.3f} PW, implied {r["implied"].max():.3f}, TE {r["TE"].max():.3f}; RMS(direct-implied) {np.sqrt(np.mean(diff**2)):.3f} PW; max|diff| {abs(diff).max():.3f}')
