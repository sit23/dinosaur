"""Snapshot vortex census (no tracking): coherent vorticity anomalies poleward of 50 deg at ~1 bar.
Vortex = connected region (periodic in lon) where zeta' = zeta - zonal mean exceeds 2 x the global (50-87.5 deg) std of zeta',
with >= 4 grid points. Cyclonic = zeta' has the sign of f. The pole-most 2 rows (|lat| > 87.5) are excluded; the pole cap is
reported separately as the mean |zeta'| on those rows. python vortex_census.py RUN_DIR [N_SNAPSHOTS]"""
import glob, sys
import numpy as np, xarray as xr
from scipy import ndimage
run = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 40
fs = sorted(glob.glob(f'{run}/*_chunk_*.nc'))[-N:]
a = 25559e3
import os; NMAX = int(os.environ.get('CENSUS_NMAX', 0))  # optional: census on zeta truncated to n <= NMAX
G = None
recs = []; polerow = []
for f in fs:
  ds = xr.open_dataset(f); sig = ds.level.values; k = int(np.argmin(abs(sig * 3 - 1.0)))
  z = ds.vorticity.isel(level=k, time=-1).transpose('lat', 'lon').values.astype(float)
  lat = ds.lat.values; lon = ds.lon.values
  if NMAX and G is None:
    import dinosaur; G = dinosaur.spherical_harmonic.Grid.construct(max_wavenumber={128: 85, 256: 170}[len(ds.lat)], gaussian_nodes=len(ds.lat) // 2)
  if NMAX:  # spectral low-pass (total wavenumber <= NMAX) to test sensitivity to near-grid-scale noise
    zm = np.asarray(G.to_modal(z.T)); zm = zm * (G.modal_axes[1][None, :] <= NMAX); z = np.asarray(G.to_nodal(zm)).T
  zp = z - z.mean(1, keepdims=True)
  band = (abs(lat) >= 50) & (abs(lat) <= 87.5)
  thr = 2 * zp[band].std()
  dA = np.broadcast_to((a * np.deg2rad(lon[1] - lon[0])) * (a * np.deg2rad(np.abs(np.gradient(lat))))[:, None] * np.cos(np.deg2rad(lat))[:, None], z.shape)
  for hemi, hm in (('N', (lat >= 50) & (lat <= 87.5)), ('S', (lat <= -50) & (lat >= -87.5))):
    sgnf = 1 if hemi == 'N' else -1
    for kind, mask in (('cyc', sgnf * zp > thr), ('anti', sgnf * zp < -thr)):
      m = mask & hm[:, None]
      lab, n = ndimage.label(m)
      # merge across the lon wrap
      for r in range(m.shape[0]):
        if lab[r, 0] and lab[r, -1] and lab[r, 0] != lab[r, -1]:
          lab[lab == lab[r, -1]] = lab[r, 0]
      for i in np.unique(lab[lab > 0]):
        sel = lab == i
        if sel.sum() < 4: continue
        area = dA[sel].sum()
        recs.append((hemi, kind, np.sqrt(area / np.pi) / 1e3, abs(zp[sel]).max(), np.average(abs(lat)[np.where(sel)[0]])))
  polerow.append(abs(zp[abs(lat) > 87.5]).mean() / zp[band].std())
nsnap = len(fs)
print(f'{run.split("/")[-1]}: {nsnap} snapshots (one per 50 d), level ~1 bar, threshold 2 std')
for kind in ('cyc', 'anti'):
  r = [x for x in recs if x[1] == kind]
  if r:
    R = np.array([x[2] for x in r]); Z = np.array([x[3] for x in r]); L = np.array([x[4] for x in r])
    print(f'  {kind:4s}: {len(r) / nsnap / 2:5.1f} per hemisphere per snapshot; radius median {np.median(R):5.0f} km (IQR {np.percentile(R, 25):.0f}-{np.percentile(R, 75):.0f}); '
          f'peak |zeta\'| median {np.median(Z):.2e} 1/s; mean |lat| {L.mean():.1f}')
  else:
    print(f'  {kind:4s}: none')
print(f'  pole-most 2 rows: mean |zeta\'| = {np.mean(polerow):.2f} x band std (excluded above)')
