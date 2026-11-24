"""HS recheck analysis (PREREG_HS.md). Window days 200-1,200. Total KE = time-mean of 0.5(u²+v²); mean-flow = KE of time-mean flow;
eddy = difference. lvl = unweighted level mean (by index), mass = dσ-weighted; cos-lat. Halves: 200-700, 700-1,200."""
import glob, numpy as np, xarray as xr
I = '/home/links/sit204/isca_data_ls_recheck/held_suarez_t42_ke_recheck'; S = '/disca/share/sit204/dinosaur_runs'
dsig = np.diff(np.load('heatflux_paper/hs_recheck/isca_hs_bk25.npy'))
def red(f, lat):
    w = np.cos(np.deg2rad(lat)); h = (f * w).sum(-1) / w.sum(); return np.array([h.mean(), (h * dsig).sum() / dsig.sum()])
def split(u, v, lat):
    tot = (0.5 * (u**2 + v**2)).mean((0, 3)); ub, vb = u.mean(0), v.mean(0); mn = (0.5 * (ub**2 + vb**2)).mean(-1)
    T, M = red(tot, lat), red(mn, lat); return T, M, T - M
def load(name):
    if name == 'Isca':
        s = xr.open_mfdataset(sorted(glob.glob(I + '/run*/atmos_5day_inst.nc')), combine='by_coords', decode_times=False)
        t = s.time.values - s.time.values.min() + 5; return s.ucomp.values, s.vcomp.values, s.lat.values, t, s.pfull.values
    d = xr.open_mfdataset(sorted(glob.glob(f'{S}/hs_recheck_t42_{name}/*_chunk_*.nc')), combine='by_coords')
    return d.u.transpose('time', 'level', 'lat', 'lon').values, d.v.transpose('time', 'level', 'lat', 'lon').values, d.lat.values, d.time.values.astype(float), None
m = xr.open_mfdataset(sorted(glob.glob(I + '/run*/atmos_monthly.nc')), combine='by_coords', decode_times=False)
tm = m.time.values - m.time.values.min() + 15; mm = m.sel(time=m.time[(tm > 200)])
lat = m.lat.values
Tsq = red((0.5 * (mm.ucomp_sq + mm.vcomp_sq)).mean(['time', 'lon']).values, lat)
Mm = red((0.5 * (mm.ucomp.mean('time')**2 + mm.vcomp.mean('time')**2)).mean('lon').values, lat)
print(f'Isca every-step u² (30-d means, days ~200-1,200, n={mm.time.size}): total {Tsq[0]:.2f}/{Tsq[1]:.2f}, mean-flow {Mm[0]:.2f}/{Mm[1]:.2f}, eddy {Tsq[0]-Mm[0]:.2f}/{Tsq[1]-Mm[1]:.2f}')
R = {}
for name in ['Isca', 'H1', 'H3']:
    u, v, la, t, p = load(name); r = {}
    for lab, (a, b) in {'200-1200': (200, 1200), '200-700': (200, 700), '700-1200': (700, 1200)}.items():
        k = (t > a) & (t <= b + 1e-6); r[lab] = split(u[k], v[k], la) + (k.sum(),)
    R[name] = r
    um = u[(t > 200)].mean((0, 3)); kz = int(np.argmin(np.abs(np.arange(um.shape[0]) - 0)))
    jet = um.max(); jlat = la[np.unravel_index(um.argmax(), um.shape)[1]]
    print(f"{name}: " + '  '.join(f"{lab}: tot {x[0][0]:.2f}/{x[0][1]:.2f} mean {x[1][0]:.2f}/{x[1][1]:.2f} EDDY {x[2][0]:.2f}/{x[2][1]:.2f} (n={x[3]})" for lab, x in r.items()) + f"  max[ū] {jet:.1f} at {jlat:.0f}°")
print('Isca snapshot oracle (total, lvl): snapshots', round(R['Isca']['200-1200'][0][0], 3), 'vs every-step', round(Tsq[0], 3), 'ratio', round(R['Isca']['200-1200'][0][0] / Tsq[0], 3))
for name in ['H1', 'H3']:
    print(name, 'ratio to Isca (lvl/mass):', '  '.join(f"{lab}: eddy {R[name][lab][2][0]/R['Isca'][lab][2][0]:.2f}/{R[name][lab][2][1]/R['Isca'][lab][2][1]:.2f} mean {R[name][lab][1][0]/R['Isca'][lab][1][0]:.2f}/{R[name][lab][1][1]/R['Isca'][lab][1][1]:.2f}" for lab in R[name]))
print('Isca halves eddy (lvl):', round(R['Isca']['200-700'][2][0], 2), round(R['Isca']['700-1200'][2][0], 2), ' eddy fraction', round(R['Isca']['200-1200'][2][0] / R['Isca']['200-1200'][0][0], 3))
