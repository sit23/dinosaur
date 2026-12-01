"""D68 sweep gates (ii)/(iii) per run (pre-registered, sb81_revalidation.md "D68 production sweep"):
(ii) column storage (mass-weighted cp dT/dt) over the last 2,000 d of main < 0.3 W/m2;
(iii) |mass-weighted total-KE trend| < 1 %/1,000 d over the last 2,000 d AND last two 600-d mean-flow blocks within 3 %;
if not converged: refit A - B exp(-t/tau) (from day 1,200) for mean-flow and eddy. Block-wise loading. Usage: sweep_score.py RUN_DIR_SUFFIX...
(e.g. 8_D68). Days = days of the main directory."""
import glob, sys, numpy as np, xarray as xr
from scipy.optimize import curve_fit
S = '/disca/share/sit204/dinosaur_runs/smallJ_t85_validated_vdiffD_keheatU_t00off_sb81_gmIC_del_flux_'
B = '/home/links/sit204/isca_data_drag_full/small_giant_planet_t85_low_diss_consv_energy_drag_full_del_flux_0.0'
m0 = xr.open_dataset(f'{B}_del8/run0151/atmos_3monthly.nc', decode_times=False); dsig = np.diff(np.atleast_2d(m0.bk.values)[0]); p = m0.pfull.values; k1 = int(np.argmin(np.abs(p * 100 - 1e5)))
CP, M = 3750 / 0.3034, 3e5 / 7.77
def fit(x, y, lab):
    sel = x >= 1200; f = lambda t, A, Bb, tau: A - Bb * np.exp(-t / tau)
    try:
        pr, cv = curve_fit(f, x[sel], y[sel], p0=(y[sel][-1], y[sel][-1] - y[sel][0], 2000), maxfev=20000); e = np.sqrt(np.diag(cv))
        return f'{lab} asymptote {pr[0]:.2f} ± {e[0]:.2f} (tau {pr[2]:.0f} ± {e[2]:.0f} d)'
    except Exception as ex: return f'{lab} fit failed'
for run in sys.argv[1:]:
    fs = sorted(glob.glob(S + run + '/*_chunk_*.nc')); t0 = np.array([float(xr.open_dataset(f).time.values[0]) for f in fs]); tend = float(xr.open_dataset(fs[-1]).time.values[-1])
    out, kts, Tm = [], [], []
    for a in range(0, int(tend) - 599, 600):
        sel = [f for f, tt in zip(fs, t0) if a < tt <= a + 600 + 1e-6]
        if len(sel) < 15: continue
        d = xr.concat([xr.open_dataset(f) for f in sel], 'time'); t = d.time.values.astype(float); lat = d.lat.values; w = np.cos(np.deg2rad(lat))
        red = lambda f: float(((((f * w).sum(-1) / w.sum())) * dsig).sum() / dsig.sum())
        u = d.u.transpose('time', 'level', 'lat', 'lon').values; v = d.v.transpose('time', 'level', 'lat', 'lon').values
        k = (t > a) & (t <= a + 600); uu, vv = u[k], v[k]
        Mf = red((0.5 * (uu.mean(0)**2 + vv.mean(0)**2)).mean(-1)); Tt = red((0.5 * (uu**2 + vv**2)).mean((0, 3)))
        out.append((a + 300, Mf, Tt - Mf, uu.mean((0, 3))[k1, np.argmin(abs(lat))]))
    for f in [f for f, tt in zip(fs, t0) if tt > tend - 2000 - 30]:
        d = xr.open_dataset(f); w = np.cos(np.deg2rad(d.lat.values))
        u = d.u.transpose('time', 'level', 'lat', 'lon').values; v = d.v.transpose('time', 'level', 'lat', 'lon').values; T = d.temperature.transpose('time', 'level', 'lat', 'lon').values
        for i in range(u.shape[0]):
            ti = float(d.time.values[i])
            if ti <= tend - 2000: continue
            kts.append((ti, float(((((0.5 * (u[i]**2 + v[i]**2)).mean(-1) * w).sum(-1) / w.sum()) * dsig).sum() / dsig.sum())))
            Tm.append((ti, float((((T[i].mean(-1) * w).sum(-1) / w.sum()) * dsig).sum())))
    X = np.array(out); kts = np.array(kts); Tm = np.array(Tm)
    tr = np.polyfit(kts[:, 0], kts[:, 1], 1)[0] * 1000 / kts[:, 1].mean() * 100
    sto = np.polyfit(Tm[:, 0], Tm[:, 1], 1)[0] / 86400 * CP * M
    blk = 100 * (X[-1, 1] / X[-2, 1] - 1); conv = abs(tr) < 1 and abs(blk) < 3
    print(f'== {run}: main to day {tend:.0f}')
    print('  blocks (mid-day: mean-flow / eddy / u_eq):', '  '.join(f'{int(r[0])}: {r[1]:.2f}/{r[2]:.2f}/{r[3]:.1f}' for r in X))
    print(f'  (ii) storage last 2,000 d: {sto:+.3f} W/m2 -> {"PASS" if abs(sto) < 0.3 else "FAIL"}')
    print(f'  (iii) KE trend last 2,000 d {tr:+.2f} %/1000 d; last two mean-flow blocks {blk:+.1f} % -> {"CONVERGED" if conv else "NOT converged"}')
    if not conv: print('   ', fit(X[:, 0], X[:, 1], 'mean-flow'), ';', fit(X[:, 0], X[:, 2], 'eddy'))
