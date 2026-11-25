"""Drag-everywhere (zero_eq_drag=False) pair: dinosaur branch vs Isca drag_full,
with the zero_eq_drag=True pair alongside, same metrics as notebook section 16.
Run from notebooks/jupiter:  python heatflux_paper/compare_dragfull.py [DINO_SPAN_DAYS]
"""
import glob, sys, numpy as np, xarray as xr
RUNS_DIR = 'runs'
ISCAIC_15 = 'grey_radiation_t85_drag_zeroeq_iscagrid_iscaIC_3bar_del_flux_0.0'
ISCA_REF = '/home/links/sit204/isca_data_intel/small_giant_planet_t85_low_diss_consv_energy_del_flux_0.0'
ISCA_FULL = '/home/links/sit204/isca_data_drag_full/small_giant_planet_t85_low_diss_consv_energy_drag_full_del_flux_0.0'
SPAN = float(sys.argv[1]) if len(sys.argv) > 1 else 2500
def logmean_centers_15(bnd):
    pc = np.empty(len(bnd) - 1)
    pc[0] = bnd[1] / np.e
    pc[1:] = (bnd[2:] - bnd[1:-1]) / np.log(bnd[2:] / bnd[1:-1])
    return pc
def cm(f, lat):
    w = np.cos(np.deg2rad(lat)); return (f * w).sum(-1) / w.sum()

def dino(dirname, span=SPAN):
    fs = sorted(glob.glob(f'{RUNS_DIR}/{dirname}/*_chunk_*.nc'))
    ends = []
    for f in fs:
        d = xr.open_dataset(f); ends.append(float(d.time.values[-1])); d.close()
    sel = [f for f, e in zip(fs, ends) if e > ends[-1] - span]
    ds = xr.open_mfdataset(sel, combine='by_coords')
    nan = bool(np.isnan(ds['u']).any())
    u, v, T = ds['u'], ds['v'], ds['temperature']
    um, vm, Tm = (x.mean(['time', 'lon']) for x in (u, v, T))
    out = dict(lat=ds.lat.values,
               T=Tm.transpose('level', 'lat').compute().values, u=um.transpose('level', 'lat').compute().values,
               vT=((v * T).mean(['time', 'lon']) - vm * Tm).transpose('level', 'lat').compute().values,
               ke=float(cm((0.5 * (u**2 + v**2)).mean(['time', 'lon', 'level']).compute().values, ds.lat.values)),
               days=(float(ds.time.min()), float(ds.time.max())), nan=nan, n=len(sel))
    ds.close(); return out

def isca(base, n_runs=10, total=150):
    ds = xr.open_mfdataset([f'{base}/run{i:04d}/atmos_3monthly.nc' for i in range(total - n_runs + 1, total + 1)],
                           combine='by_coords', decode_times=False)
    um, vm, Tm = (ds[k].mean(['time', 'lon']) for k in ('ucomp', 'vcomp', 'temp'))
    out = dict(lat=ds.lat.values, p=ds.pfull.values * 100, bk=np.atleast_2d(ds['bk'].values)[0],
               T=Tm.compute().values, u=um.compute().values,
               vT=(ds['vcomp_temp'].mean(['time', 'lon']) - vm * Tm).compute().values,
               ke=float(cm((0.5 * (ds['ucomp']**2 + ds['vcomp']**2)).mean(['time', 'lon', 'pfull']).compute().values, ds.lat.values)),
               days=(float(ds.time.min()), float(ds.time.max())), nan=False, n=n_runs)
    ds.close(); return out

def metrics(d, p, bk, cp):
    lat = d['lat']; k1 = int(np.argmin(np.abs(p - 1e5)))
    band = (np.abs(lat) > 15) & (np.abs(lat) < 35)
    polar, upper = np.abs(lat) > 70, p < 1e4
    w = np.cos(np.deg2rad(lat))
    dp = np.diff(bk * 3e5)
    H = 2 * np.pi * 25559e3 * w * cp / 7.77 * (d['vT'] * dp[:, None]).sum(0)
    return dict(ke=d['ke'], jet=float(d['u'][k1, band].max()), eq_u=float(d['u'][k1, np.argmin(np.abs(lat))]),
                tpol=float((d['T'][np.ix_(upper, polar)] * w[polar]).sum() / (w[polar].sum() * upper.sum())),
                Tgm=cm(d['T'], lat), Hn=H.max() / 1e15, Hlat=float(lat[H.argmax()]))

ir, iF = isca(ISCA_REF), isca(ISCA_FULL)
p, bk = ir['p'], ir['bk']
pairs = [('zero_eq_drag=True ', dino(ISCAIC_15), ir)]
if glob.glob(f'{RUNS_DIR}/{ISCAIC_15}_DRAGFULL_TEST/*_chunk_*.nc'):
    pairs.append(('zero_eq_drag=False', dino(ISCAIC_15 + '_DRAGFULL_TEST'), iF))
print(f"{'case':30s} {'days':>13} {'KE':>5} {'jet15-35':>8} {'u_eq':>6} {'Tpol':>6} {'vT N PW@lat':>12} {'T_gm RMS':>8} {'T_zm RMS':>8} nan")
for tag, dn, isc in pairs:
    md, mi = metrics(dn, p, bk, 3750.0 / 0.3034), metrics(isc, p, bk, 12360.0)  # each model's own cp
    rgm = float(np.sqrt(np.mean((md['Tgm'] - mi['Tgm'])**2))); rzm = float(np.sqrt(np.mean((dn['T'] - isc['T'])**2)))
    for who, m, d, extra in [('dino', md, dn, f'{rgm:8.2f} {rzm:8.2f}'), ('Isca', mi, isc, '')]:
        print(f"{tag+' '+who:30s} {d['days'][0]:6.0f}-{d['days'][1]:6.0f} {m['ke']:5.0f} {m['jet']:8.1f} {m['eq_u']:6.1f} {m['tpol']:6.1f} {m['Hn']:5.1f}@{m['Hlat']:5.1f} {extra:>17} {d['nan']}")
