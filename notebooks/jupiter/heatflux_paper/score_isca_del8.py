"""I-del8 (pre-registered in sb81_revalidation.md): Isca drag_full with resolution-dependent del^8 vs Isca-cutoff (keext), and dino T4/A vs both.
GR-12 definitions; lvl and dσ-mass weighting, cos-lat. Isca-del8 window: last 1,800 d (runs 161-170)."""
import glob, numpy as np, xarray as xr
B = '/home/links/sit204/isca_data_drag_full/small_giant_planet_t85_low_diss_consv_energy_drag_full_del_flux_0.0'; S = '/disca/share/sit204/dinosaur_runs/'
def isca(path, runs):
    m = xr.open_mfdataset([f'{path}/run{i:04d}/atmos_3monthly.nc' for i in runs], combine='by_coords', decode_times=False)
    s = xr.open_mfdataset([f'{path}/run{i:04d}/atmos_10day_inst.nc' for i in runs], combine='by_coords', decode_times=False)
    return m, s
def stats(m, s):
    lat = m.lat.values; w = np.cos(np.deg2rad(lat)); dsig = np.diff(np.atleast_2d(m.bk.values)[0]); p = m.pfull.values; k1 = int(np.argmin(np.abs(p * 100 - 1e5)))
    red = lambda f: (float(((f * w).sum(-1) / w.sum()).mean()), float((((f * w).sum(-1) / w.sum()) * dsig).sum() / dsig.sum()))
    T = red((0.5 * (m.ucomp_sq + m.vcomp_sq)).mean(['time', 'lon']).values); M = red((0.5 * (m.ucomp.mean('time')**2 + m.vcomp.mean('time')**2)).mean('lon').values)
    Ts = red((0.5 * (s.ucomp**2 + s.vcomp**2)).mean(['time', 'lon']).values)
    ks = (((0.5 * (s.ucomp**2 + s.vcomp**2)).mean(['lon', 'pfull']) * w).sum('lat') / w.sum()).compute()
    t = s.time.values; sel = t > t.max() - 1000; tr = np.polyfit(t[sel], ks.values[sel], 1)[0] * 1000 / float(ks.values[sel].mean()) * 100
    ue = float(m.ucomp.mean(['time', 'lon']).isel(pfull=k1).values[np.argmin(abs(lat))])
    return dict(T=T, M=M, E=(T[0] - M[0], T[1] - M[1]), oracle=Ts[0] / T[0], ueq=ue, trend=tr)
c = stats(*isca(B + '_keext', range(151, 161))); d8 = stats(*isca(B + '_del8', range(161, 171)))
for n, r in [('Isca-cutoff (keext)', c), ('Isca-del8', d8)]:
    print(f"{n}: total {r['T'][0]:.2f}/{r['T'][1]:.2f} mean {r['M'][0]:.2f}/{r['M'][1]:.2f} eddy {r['E'][0]:.2f}/{r['E'][1]:.2f} u_eq {r['ueq']:.1f} oracle {r['oracle']:.3f} trend {r['trend']:+.1f} %/1000 d")
print(f"Isca-del8 / Isca-cutoff: eddy {d8['E'][0]/c['E'][0]:.2f}/{d8['E'][1]/c['E'][1]:.2f}  mean-flow {d8['M'][0]/c['M'][0]:.2f}/{d8['M'][1]/c['M'][1]:.2f}  total {d8['T'][0]/c['T'][0]:.2f}/{d8['T'][1]/c['T'][1]:.2f}")
# dino runs (numbers from score_T4.py, lvl/mass): A and T4
dino = {'A (paper filter)': ((13.98, 14.66), (10.47, 10.48), -9.0), 'T4 (del8)': ((20.04, 23.43), (12.04, 12.99), -12.3)}
for n, (T, M, ue) in dino.items():
    E = (T[0] - M[0], T[1] - M[1])
    print(f"{n} vs Isca-del8: eddy {E[0]/d8['E'][0]:.2f}/{E[1]/d8['E'][1]:.2f} mean-flow {M[0]/d8['M'][0]:.2f}/{M[1]/d8['M'][1]:.2f} total {T[0]/d8['T'][0]:.2f}/{T[1]/d8['T'][1]:.2f} u_eq {ue} vs {d8['ueq']:.1f}")
