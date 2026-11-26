"""Review round 3: 600-d block series (mean-flow KE of each block's time-mean flow, eddy KE, u_eq; mass-weighted) for Isca-del8 and dino T4,
and a fit A - B*exp(-t/tau) (from 1,200 d after the switch) with 1-sigma errors from the covariance."""
import glob, numpy as np, xarray as xr
from scipy.optimize import curve_fit
B = '/home/links/sit204/isca_data_drag_full/small_giant_planet_t85_low_diss_consv_energy_drag_full_del_flux_0.0'; S = '/disca/share/sit204/dinosaur_runs/'
m0 = xr.open_dataset(f'{B}_del8/run0151/atmos_3monthly.nc', decode_times=False); dsig = np.diff(np.atleast_2d(m0.bk.values)[0]); p = m0.pfull.values; k1 = int(np.argmin(np.abs(p * 100 - 1e5)))
def series(u, v, t, lat):
    w = np.cos(np.deg2rad(lat)); red = lambda f: float(((((f * w).sum(-1) / w.sum())) * dsig).sum() / dsig.sum())
    out = []
    for a in range(0, int(t.max()) - 599, 600):
        k = (t > a) & (t <= a + 600)
        if k.sum() < 40: continue
        uu, vv = u[k], v[k]; M = red((0.5 * (uu.mean(0)**2 + vv.mean(0)**2)).mean(-1)); T = red((0.5 * (uu**2 + vv**2)).mean((0, 3)))
        out.append((a + 300, M, T - M, uu.mean((0, 3))[k1, np.argmin(abs(lat))]))
    return np.array(out)
def fit(x, y, lab):
    sel = x >= 1200
    try:
        f = lambda t, A, Bb, tau: A - Bb * np.exp(-t / tau)
        pr, cv = curve_fit(f, x[sel], y[sel], p0=(y[sel][-1], y[sel][-1] - y[sel][0], 2000), maxfev=20000); e = np.sqrt(np.diag(cv))
        print(f'   fit {lab}: asymptote {pr[0]:.2f} ± {e[0]:.2f}, tau {pr[2]:.0f} ± {e[2]:.0f} d; last block {y[-1]:.2f} ({100*(y[-1]/pr[0]-1):+.1f} % of asymptote)')
    except Exception as ex: print('   fit failed', lab, ex)
s = xr.open_mfdataset([f'{B}_del8/run{i:04d}/atmos_10day_inst.nc' for i in range(151, 185)], combine='by_coords', decode_times=False)
I = series(s.ucomp.values, s.vcomp.values, s.time.values - 27000, s.lat.values)
import sys
runs = [('Isca-del8', I)]
for tag in (sys.argv[1:] or ['T4']):
    d = xr.open_mfdataset(sorted(glob.glob(S + f'smallJ_t85_validated_*sb81_gmIC_del_flux_0_{tag}/*_chunk_*.nc')), combine='by_coords')
    runs.append(('dino ' + tag, series(d.u.transpose('time', 'level', 'lat', 'lon').values, d.v.transpose('time', 'level', 'lat', 'lon').values, d.time.values.astype(float), d.lat.values)))
for name, X in runs:
    print(name, 'blocks (mid-day: mean-flow / eddy / u_eq):', '  '.join(f'{int(r[0])}: {r[1]:.2f}/{r[2]:.2f}/{r[3]:.1f}' for r in X))
    fit(X[:, 0], X[:, 1], 'mean-flow (mass)'); fit(X[:, 0], X[:, 2], 'eddy (mass)')
