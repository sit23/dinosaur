"""Drift-robustness of the L&S eddy-KE ratios (5-d snapshots for all runs): eddy KE in two sub-windows, and zonal-deviation
(stationary+transient wave) KE 0.5<(u-[u])²+(v-[v])²> which zonal-mean drift cannot contaminate. lvl/mass as analyse_ls.py."""
import glob, numpy as np, xarray as xr
I = '/home/links/sit204/isca_data_ls_recheck/lian_showman_jupiter_modeB_t85_1500day_ke'; S = '/disca/share/sit204/dinosaur_runs'
bk = np.load('heatflux_paper/ls_recheck/isca_ls_bk60.npy'); dsig = np.diff(bk)
def red(f, lat):
    w = np.cos(np.deg2rad(lat)); h = (f * w).sum(-1) / w.sum(); return float(h.mean()), float((h * dsig).sum() / dsig.sum())
def load(name):
    if name == 'Isca':
        s = xr.open_mfdataset(sorted(glob.glob(I + '/run*/atmos_5day_inst.nc')), combine='by_coords', decode_times=False)
        t = s.time.values - s.time.values.min() + 5; return s.ucomp.values, s.vcomp.values, s.lat.values, t
    d = xr.open_mfdataset(sorted(glob.glob(f'{S}/ls_recheck_modeB_t85_{name}/*_chunk_*.nc')), combine='by_coords')
    return (d.u.transpose('time', 'level', 'lat', 'lon').compute().values, d.v.transpose('time', 'level', 'lat', 'lon').compute().values, d.lat.values, d.time.values.astype(float))
out = {}
for name in ['Isca', 'D1', 'D3']:
    u, v, lat, t = load(name); r = {}
    import sys
    E = float(sys.argv[1]) if len(sys.argv) > 1 else 1500
    for lab, (a, b) in {'first half': (E - 500, E - 250), 'second half': (E - 250, E), 'full 500 d': (E - 500, E)}.items():
        k = (t > a) & (t <= b + 1e-6); uu, vv = u[k], v[k]
        tot = (0.5 * (uu**2 + vv**2)).mean((0, 3)); ub, vb = uu.mean(0), vv.mean(0); mn = (0.5 * (ub**2 + vb**2)).mean(-1)
        T, M = red(tot, lat), red(mn, lat); r['eddy ' + lab] = (T[0] - M[0], T[1] - M[1])
    k = (t > E - 500) & (t <= E + 1e-6); uu, vv = u[k], v[k]
    zd = (0.5 * ((uu - uu.mean(-1, keepdims=True))**2 + (vv - vv.mean(-1, keepdims=True))**2)).mean((0, 3)); r['zonal-dev KE'] = red(zd, lat)
    out[name] = r; print(name, '  '.join(f'{k}: {x[0]:.3f}/{x[1]:.3f}' for k, x in r.items()), f'(n={k.sum()})')
for name in ['D1', 'D3']:
    print(name, 'ratio to Isca (lvl/mass): ' + '  '.join(f'{k}: {out[name][k][0]/out["Isca"][k][0]:.2f}/{out[name][k][1]/out["Isca"][k][1]:.2f}' for k in out[name]))
