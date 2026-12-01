"""Round 5 item 2: mean-flow / eddy partition on non-overlapping W-day windows (mean flow = KE of each window's time-mean flow;
mass-weighted, cos-lat), plus total KE and u_eq (partition-independent), from START. Usage: sweep_windows.py RUN START W"""
import glob, sys, numpy as np, xarray as xr
S = '/disca/share/sit204/dinosaur_runs/smallJ_t85_validated_vdiffD_keheatU_t00off_sb81_gmIC_del_flux_'
B = '/home/links/sit204/isca_data_drag_full/small_giant_planet_t85_low_diss_consv_energy_drag_full_del_flux_0.0'
m0 = xr.open_dataset(f'{B}_del8/run0151/atmos_3monthly.nc', decode_times=False); dsig = np.diff(np.atleast_2d(m0.bk.values)[0]); p = m0.pfull.values; k1 = int(np.argmin(np.abs(p * 100 - 1e5)))
run, start, W = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
fs = sorted(glob.glob(S + run + '/*_chunk_*.nc')); t0 = np.array([float(xr.open_dataset(f).time.values[0]) for f in fs]); tend = float(xr.open_dataset(fs[-1]).time.values[-1])
rows = []
a = start
while a + W <= tend + 1e-6:
    sel = [f for f, tt in zip(fs, t0) if a < tt <= a + W + 1e-6]
    d = xr.concat([xr.open_dataset(f) for f in sel], 'time'); t = d.time.values.astype(float); k = (t > a) & (t <= a + W)
    w = np.cos(np.deg2rad(d.lat.values)); red = lambda f: float(((((f * w).sum(-1) / w.sum())) * dsig).sum() / dsig.sum())
    u = d.u.transpose('time', 'level', 'lat', 'lon').values[k]; v = d.v.transpose('time', 'level', 'lat', 'lon').values[k]
    Mf = red((0.5 * (u.mean(0)**2 + v.mean(0)**2)).mean(-1)); Tt = red((0.5 * (u**2 + v**2)).mean((0, 3)))
    rows.append((a, Mf, Tt - Mf, Tt, u.mean((0, 3))[k1, np.argmin(abs(d.lat.values))])); del u, v, d
    a += W
R = np.array(rows)
print(f'{run} windows of {W:.0f} d from {start:.0f}:', '  '.join(f'{int(r[0])}: {r[1]:.2f}/{r[2]:.2f}/{r[3]:.2f}/{r[4]:.1f}' for r in R))
n = len(R)
for i, lab in [(1, 'mean-flow'), (2, 'eddy'), (3, 'total'), (4, 'u_eq')]:
    x = R[:, i]; print(f'  {lab}: {x.mean():.2f} ± {x.std(ddof=1)/np.sqrt(n):.2f} (s.e., n={n}; sd {x.std(ddof=1):.2f})')
