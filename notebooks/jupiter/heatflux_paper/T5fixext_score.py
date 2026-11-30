"""Score the T5fix extension (T5fix 0-6,000 d + ext 6,000-10,020 d) against the criteria pre-registered in
sb81_revalidation.md "T5fix extension": convergence (mass-weighted total-KE trend over the last 2,000 d < 1 %/1000 d AND last two
600-d mean-flow blocks within 3 %), 600-d block series + asymptote refit (from day 1,200), last-1,800-d metrics.
Block-wise loading (memory). Definitions as blocks_fit.py / score_T4.py (mass = dsigma weights, cos-lat)."""
import glob, numpy as np, xarray as xr
from scipy.optimize import curve_fit
S = '/disca/share/sit204/dinosaur_runs/smallJ_t85_validated_vdiffD_keheatU_t00off_sb81_gmIC_del_flux_0_'
B = '/home/links/sit204/isca_data_drag_full/small_giant_planet_t85_low_diss_consv_energy_drag_full_del_flux_0.0'
m0 = xr.open_dataset(f'{B}_del8/run0151/atmos_3monthly.nc', decode_times=False); dsig = np.diff(np.atleast_2d(m0.bk.values)[0]); p = m0.pfull.values; k1 = int(np.argmin(np.abs(p * 100 - 1e5)))
files = [(f, 0.0) for f in sorted(glob.glob(S + 'T5fix/*_chunk_*.nc'))] + [(f, 6000.0) for f in sorted(glob.glob(S + 'T5fixext/*_chunk_*.nc'))]
print('chunks', len(files))
def load(fl):
    ds = [xr.open_dataset(f).assign_coords(time=lambda x, o=o: x.time.astype(float) + o) for f, o in fl]
    d = xr.concat(ds, 'time'); return d.u.transpose('time', 'level', 'lat', 'lon').values, d.v.transpose('time', 'level', 'lat', 'lon').values, d.time.values, d.lat.values
t0 = [float(xr.open_dataset(f).time.values[0]) + o for f, o in files]
t0 = np.array(t0); print('first times T5fix/ext:', t0[0], t0[200] if len(t0) > 200 else None)
w = None; red = lambda f: float(((((f * w).sum(-1) / w.sum())) * dsig).sum() / dsig.sum())
out = []; kts = []
for a in range(0, 10020 - 599, 600):
    sel = [fo for fo, tt in zip(files, t0) if a < tt <= a + 600 + 1e-6]
    if len(sel) < 15: continue
    u, v, t, lat = load(sel); w = np.cos(np.deg2rad(lat))
    k = (t > a) & (t <= a + 600); uu, vv = u[k], v[k]
    M = red((0.5 * (uu.mean(0)**2 + vv.mean(0)**2)).mean(-1)); T = red((0.5 * (uu**2 + vv**2)).mean((0, 3)))
    out.append((a + 300, M, T - M, uu.mean((0, 3))[k1, np.argmin(abs(lat))]))
    for i in np.where(t > 10020 - 2000)[0]:
        kts.append((t[i], red((0.5 * (u[i]**2 + v[i]**2)).mean(-1))))
X = np.array(out)
print('blocks (mid-day: mean-flow / eddy / u_eq):', '  '.join(f'{int(r[0])}: {r[1]:.2f}/{r[2]:.2f}/{r[3]:.1f}' for r in X))
def fit(x, y, lab):
    sel = x >= 1200; f = lambda t, A, Bb, tau: A - Bb * np.exp(-t / tau)
    try:
        pr, cv = curve_fit(f, x[sel], y[sel], p0=(y[sel][-1], y[sel][-1] - y[sel][0], 2000), maxfev=20000); e = np.sqrt(np.diag(cv))
        print(f'   refit {lab}: asymptote {pr[0]:.2f} ± {e[0]:.2f}, tau {pr[2]:.0f} ± {e[2]:.0f} d; last block {y[-1]:.2f}')
    except Exception as ex: print('   fit failed', lab, ex)
fit(X[:, 0], X[:, 1], 'mean-flow (mass)'); fit(X[:, 0], X[:, 2], 'eddy (mass)')
kts = np.array(sorted(set(map(tuple, kts))))
tr = np.polyfit(kts[:, 0], kts[:, 1], 1)[0] * 1000 / kts[:, 1].mean() * 100
print(f'(in-loop, blocks only, ends at the last full block; the pre-registered full window 8,020-10,020 gives +4.4 %, see sb81_revalidation.md) CONVERGENCE: total-KE trend over days {kts[0,0]:.0f}-{kts[-1,0]:.0f} ({len(kts)} snaps): {tr:+.2f} %/1000 d; '
      f'last two mean-flow blocks {X[-2,1]:.2f}, {X[-1,1]:.2f} ({100*(X[-1,1]/X[-2,1]-1):+.1f} %)')
