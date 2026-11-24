"""L&S recheck analysis (pre-registered in PREREG_LS.md). Window = last 500 d (days 1,000-1,500). Total KE = time-mean of 0.5(u²+v²);
mean-flow KE = 0.5(ū²+v̄²); eddy = difference. 'lvl' = unweighted mean over levels by index (GR-12 style); 'mass' = dσ-weighted
(ps ~ uniform 25 bar, not ps-weighted). Both cos-lat weighted."""
import glob, numpy as np, xarray as xr
I = '/home/links/sit204/isca_data_ls_recheck/lian_showman_jupiter_modeB_t85_1500day_ke'
S = '/disca/share/sit204/dinosaur_runs'
bk = np.load('heatflux_paper/ls_recheck/isca_ls_bk60.npy'); dsig = np.diff(bk)
def red(f, lat, lev):  # f [level, lat] -> (lvl, mass)
    w = np.cos(np.deg2rad(lat)); h = (f * w).sum(-1) / w.sum()
    return float(h.mean()), float((h * dsig).sum() / dsig.sum())
def ke3(u, v, lat):  # u, v: arrays [time, level, lat, lon]
    tot = (0.5 * (u**2 + v**2)).mean((0, 3)); ub, vb = u.mean(0), v.mean(0); mn = (0.5 * (ub**2 + vb**2)).mean(-1)
    return red(tot, lat, None), red(mn, lat, None)
m = xr.open_mfdataset(sorted(glob.glob(I + '/run*/atmos_10day.nc'))[-10:], combine='by_coords', decode_times=False)
s_all = xr.open_mfdataset(sorted(glob.glob(I + '/run*/atmos_5day_inst.nc')), combine='by_coords', decode_times=False)
t = s_all.time.values; t0 = t.min()
s = s_all.sel(time=s_all.time[t > t.max() - 500])
lat = m.lat.values
print(f'Isca window: 10-d means n={m.time.size} ({float(m.time.min()-t0):.0f}-{float(m.time.max()-t0):.0f} d), snapshots n={s.time.size}')
tot_sq = red((0.5 * (m.ucomp_sq + m.vcomp_sq)).mean(['time', 'lon']).values, lat, None)
mn_90 = red((0.5 * (m.ucomp.mean('time')**2 + m.vcomp.mean('time')**2)).mean('lon').values, lat, None)
U, V = s.ucomp.values, s.vcomp.values  # [time, pfull, lat, lon]
(tot_sn, mn_sn) = ke3(U, V, lat)
print(f'ISCA every-step u²: total lvl/mass {tot_sq[0]:.3f}/{tot_sq[1]:.3f}; snapshots total {tot_sn[0]:.3f}/{tot_sn[1]:.3f} (oracle ratio lvl {tot_sn[0]/tot_sq[0]:.3f})')
print(f'ISCA mean-flow (10-d means) {mn_90[0]:.3f}/{mn_90[1]:.3f}; (snapshots) {mn_sn[0]:.3f}/{mn_sn[1]:.3f};  EDDY (sq) {tot_sq[0]-mn_90[0]:.3f}/{tot_sq[1]-mn_90[1]:.3f}  frac {(tot_sq[0]-mn_90[0])/tot_sq[0]:.4f}')
# gate: Isca eddy fraction days 300-400 from snapshots
g = s_all.sel(time=s_all.time[(t - t0 >= 300) & (t - t0 <= 400)]); (gt, gm) = ke3(g.ucomp.values, g.vcomp.values, lat)
print(f'GATE Isca days 300-400: total {gt[0]:.3f} mean {gm[0]:.3f} eddy {gt[0]-gm[0]:.3f} frac {(gt[0]-gm[0])/gt[0]:.4f} (gate: frac>=0.01 or eddy>=1)')
def trend(series, times):
    sl = np.polyfit(times, series, 1)[0] * 500; return 100 * sl / np.mean(series)
w = np.cos(np.deg2rad(lat))
kts = [(((0.5 * (U[i]**2 + V[i]**2)).mean(-1) * w).sum(-1) / w.sum()).mean() for i in range(U.shape[0])]
print(f'ISCA snapshot-KE trend over window {trend(np.array(kts), s.time.values):+.1f} %/500 d')
k_eq = int(np.argmin(np.abs(lat)))
uz = m.ucomp.mean(['time', 'lon']).values; ul = np.abs(uz).max()
print(f'ISCA max |[ū]| {ul:.1f} m/s')
res = {'Isca': (tot_sq, mn_90)}
import sys
for v in (sys.argv[1:] or ['D1', 'D3', 'D2']):
    ds = xr.open_mfdataset(sorted(glob.glob(f'{S}/ls_recheck_modeB_t85_{v}/*_chunk_*.nc')), combine='by_coords')
    tt = ds.time.values.astype(float); ds = ds.sel(time=ds.time[tt > tt.max() - 500])
    u = ds.u.transpose('time', 'level', 'lat', 'lon').compute().values; vv = ds.v.transpose('time', 'level', 'lat', 'lon').compute().values
    la = ds.lat.values; (T, M) = ke3(u, vv, la)
    kts = [(((0.5 * (u[i]**2 + vv[i]**2)).mean(-1) * w).sum(-1) / w.sum()).mean() for i in range(u.shape[0])]
    print(f'{v}: n={ds.time.size} total {T[0]:.3f}/{T[1]:.3f} mean {M[0]:.3f}/{M[1]:.3f} EDDY {T[0]-M[0]:.3f}/{T[1]-M[1]:.3f} frac {(T[0]-M[0])/T[0]:.4f}; '
          f'eddy ratio to Isca lvl {(T[0]-M[0])/(tot_sq[0]-mn_90[0]):.2f} mass {(T[1]-M[1])/(tot_sq[1]-mn_90[1]):.2f}; mean ratio lvl {M[0]/mn_90[0]:.2f}; trend {trend(np.array(kts), ds.time.values.astype(float)):+.1f} %/500 d; nan {bool(np.isnan(u).any())}; max|[ū]| {np.abs(u.mean((0,3))).max():.1f}')
