"""Edge-band regrowth twin: run A (full state) vs B (n >= 81 zeroed at t = 0). Prints, per snapshot, the zeta and delta variance
in the edge (n = 81-85) split into even and odd n, at level 30, normalised by A's mean. python regrow_analysis.py DIR_A DIR_B"""
import glob, sys, numpy as np, xarray as xr, dinosaur
g = dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=85, gaussian_nodes=64); _, n = g.modal_axes
EV, OD = (n >= 81) & (n <= 85) & (n % 2 == 0), (n >= 81) & (n <= 85) & (n % 2 == 1)
def series(d, k=30):
  ds = xr.open_mfdataset(sorted(glob.glob(f'{d}/*/*_chunk_*.nc')), combine='by_coords')
  out = []
  for t in range(ds.sizes['time']):
    s = ds.isel(time=t, level=k)
    row = [float(s.time)]
    for f in ('vorticity', 'divergence'):
      z = np.asarray(g.to_modal(s[f].transpose('lon', 'lat').values.astype(float)))
      row += [(z[:, EV] ** 2).sum(), (z[:, OD] ** 2).sum()]
    out.append(row)
  return np.array(out)
a, b = series(sys.argv[1]), series(sys.argv[2]); ref = a[:, 1:].mean(0)
print('day    A: zeta even/odd  delta even/odd   |   B: zeta even/odd  delta even/odd   (÷ A mean)')
for i in range(len(b)):
  if i < 12 or i % 4 == 3:
    print(f'{b[i,0]:5.2f}  ' + ' '.join(f'{x:6.2f}' for x in a[i, 1:] / ref) + '   |   ' + ' '.join(f'{x:6.2f}' for x in b[i, 1:] / ref))
