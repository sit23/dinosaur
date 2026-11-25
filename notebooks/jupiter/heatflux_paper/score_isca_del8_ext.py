"""Pre-registered follow-ups: (1) Isca-del8 equilibration in 600-d blocks (mass-weighted mean-flow KE of each block's time-mean flow);
(2) dt600 vs dt1200 at equal time since the switch (last 1,800 d, runs 175-184); dino T4 vs the equilibrated target. GR-12 definitions."""
import glob, numpy as np, xarray as xr
B = '/home/links/sit204/isca_data_drag_full/small_giant_planet_t85_low_diss_consv_energy_drag_full_del_flux_0.0'
def load(path, runs):
    s = xr.open_mfdataset([f'{path}/run{i:04d}/atmos_10day_inst.nc' for i in runs], combine='by_coords', decode_times=False)
    m = xr.open_mfdataset([f'{path}/run{i:04d}/atmos_3monthly.nc' for i in runs], combine='by_coords', decode_times=False)
    return s, m
s0, _ = load(B + '_del8', [151]); lat = s0.lat.values; w = np.cos(np.deg2rad(lat)); dsig = np.diff(np.atleast_2d(_.bk.values)[0]); p = s0.pfull.values; k1 = int(np.argmin(np.abs(p * 100 - 1e5)))
def red(f): h = (f * w).sum(-1) / w.sum(); return float(h.mean()), float((h * dsig).sum() / dsig.sum())
def split(u, v):
    T = red((0.5 * (u**2 + v**2)).mean((0, 3))); M = red((0.5 * (u.mean(0)**2 + v.mean(0)**2)).mean(-1)); return T, M, (T[0] - M[0], T[1] - M[1])
# (1) blocks over the whole post-switch record (snapshots)
s, _ = load(B + '_del8', range(151, 185)); t = s.time.values; t0 = 27000
print('EXT 600-d blocks since switch: [days] mean-flow lvl/mass | eddy lvl/mass')
blocks = []
for a in range(0, 6120, 600):
    k = (t - t0 > a) & (t - t0 <= a + 600)
    if k.sum() < 50: continue
    u = s.ucomp.values[k]; v = s.vcomp.values[k]; T, M, E = split(u, v); blocks.append(M[1])
    print(f'  {a:5d}-{a+600:5d}: mean {M[0]:.2f}/{M[1]:.2f} | eddy {E[0]:.2f}/{E[1]:.2f} | u_eq {u.mean((0,3))[k1, np.argmin(abs(lat))]:.1f}')
print(f'EQUILIBRATION (last two blocks, mass-weighted mean-flow change): {100*(blocks[-1]-blocks[-2])/blocks[-2]:+.1f} %  (criterion < 3 %)')
# (2) last 1,800 d, ext vs dt600, every-step u² (atmos_3monthly) + mean flow
res = {}
for n, path in [('EXT dt1200', B + '_del8'), ('DT600', B + '_del8_dt600')]:
    _, m = load(path, range(175, 185))
    T = red((0.5 * (m.ucomp_sq + m.vcomp_sq)).mean(['time', 'lon']).values); M = red((0.5 * (m.ucomp.mean('time')**2 + m.vcomp.mean('time')**2)).mean('lon').values)
    ue = float(m.ucomp.mean(['time', 'lon']).isel(pfull=k1).values[np.argmin(abs(lat))]); res[n] = (T, M, (T[0] - M[0], T[1] - M[1]), ue)
    print(f'{n} (last 1,800 d): total {T[0]:.2f}/{T[1]:.2f} mean {M[0]:.2f}/{M[1]:.2f} eddy {T[0]-M[0]:.2f}/{T[1]-M[1]:.2f} u_eq {ue:.1f}')
a, b = res['DT600'], res['EXT dt1200']
print(f"DT600/EXT: eddy {a[2][0]/b[2][0]:.2f}/{a[2][1]/b[2][1]:.2f} mean {a[1][0]/b[1][0]:.2f}/{a[1][1]/b[1][1]:.2f} du_eq {a[3]-b[3]:+.1f}  (dt matters if >15 % or >2 m/s)")
for n, (T, M, ue) in {'dino A': ((13.98, 14.66), (10.47, 10.48), -9.0), 'dino T4': ((20.04, 23.43), (12.04, 12.99), -12.3)}.items():
    E = (T[0] - M[0], T[1] - M[1])
    print(f"{n} vs EXT (equal-filter target, last 1,800 d): eddy {E[0]/b[2][0]:.2f}/{E[1]/b[2][1]:.2f} mean {M[0]/b[1][0]:.2f}/{M[1]/b[1][1]:.2f} u_eq {ue} vs {b[3]:.1f}")
