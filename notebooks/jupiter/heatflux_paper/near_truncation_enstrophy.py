import glob, sys, numpy as np, xarray as xr, dinosaur
g = dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=85, gaussian_nodes=64)
m, n = g.modal_axes; M, N = np.meshgrid(m, n, indexing='ij')
for run in sys.argv[1:]:
  E = 0; fs = sorted(glob.glob(f'{run}/*_chunk_*.nc'))[-10:]
  for f in fs:
    for lev in (30, 39, 20):
      pass
    s = xr.open_dataset(f).isel(time=-1)
    z = np.asarray(g.to_modal(s.vorticity.transpose('level', 'lon', 'lat').values.astype(np.float64)))
    E = E + (z**2)
  hi = (N >= 81) & (N <= 85); tot = E[:, (N >= 1)].sum(-1)
  frac = E[:, hi].sum(-1) / tot
  lv = [0, 10, 20, 30, 35, 39]
  em = np.array([E[30][hi & (M == k)].sum() for k in range(0, 86)]) / E[30][hi].sum()
  top = np.argsort(em)[::-1][:5]
  print(run.split('/')[-1][:45], 'n81-85 enstrophy frac by level', ' '.join(f'{k}:{frac[k]:.3f}' for k in lv), '| lev30 top m:', ' '.join(f'm{k}={em[k]:.2f}' for k in top))
