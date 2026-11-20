"""KE averaging-order check (Stephen 2026-11-20). Isca drag_full continuation runs 151-160 (days 27,000-28,800) saves:
  atmos_3monthly: 90-d means of u, v and of u², v² (accumulated EVERY timestep) -> total KE incl. eddies;
  atmos_10day_inst: instantaneous snapshots every 10 d (as dinosaur saves).
All KE: 0.5(u²+v²), zonal mean, cos-lat weighted, unweighted mean over the 40 levels (by index), J/kg.
  K_total_sq   = time-mean of every-step u² (Isca only)
  K_total_snap = time-mean of snapshot u² (both codes)
  K_mean_snap  = KE of the time-mean flow, mean taken over snapshots (both codes)
  K_mean_90d   = KE of the time-mean flow, mean taken over 90-d means (Isca only)
  EKE = K_total - K_mean (transient + stationary-eddy-free part: the time-mean flow includes stationary waves)."""
import glob, numpy as np, xarray as xr
I = '/home/links/sit204/isca_data_drag_full/small_giant_planet_t85_low_diss_consv_energy_drag_full_del_flux_0.0_keext'
S = '/disca/share/sit204/dinosaur_runs'
def gm(f, lat):  # f[level, lat] or [lat]; level-mean then cos-lat mean
    w = np.cos(np.deg2rad(lat)); f = f.mean(0) if f.ndim == 2 else f
    return float((f * w).sum() / w.sum())
m = xr.open_mfdataset(sorted(glob.glob(I + '/run*/atmos_3monthly.nc')), combine='by_coords', decode_times=False)
s = xr.open_mfdataset(sorted(glob.glob(I + '/run*/atmos_10day_inst.nc')), combine='by_coords', decode_times=False)
lat = m.lat.values
print(f"Isca window: 90-d means {float(m.time.min()):.0f}-{float(m.time.max()):.0f} (n={m.time.size}); snapshots {float(s.time.min()):.0f}-{float(s.time.max()):.0f} (n={s.time.size})")
r = {}
r['K_total_sq'] = gm((0.5 * (m.ucomp_sq + m.vcomp_sq)).mean(['time', 'lon']).values, lat)
r['K_total_snap'] = gm((0.5 * (s.ucomp**2 + s.vcomp**2)).mean(['time', 'lon']).values, lat)
ub, vb = s.ucomp.mean('time'), s.vcomp.mean('time')
r['K_mean_snap'] = gm((0.5 * (ub**2 + vb**2)).mean('lon').values, lat)
ub9, vb9 = m.ucomp.mean('time'), m.vcomp.mean('time')
r['K_mean_90d'] = gm((0.5 * (ub9**2 + vb9**2)).mean('lon').values, lat)
r['K_of_90d_means'] = gm((0.5 * (m.ucomp**2 + m.vcomp**2)).mean(['time', 'lon']).values, lat)  # the old (mismatched) '9.4'-type number
print('ISCA  ' + '  '.join(f'{k} {v:.2f}' for k, v in r.items()))
print(f"ISCA  EKE (sq) {r['K_total_sq'] - r['K_mean_90d']:.2f}   EKE (snap) {r['K_total_snap'] - r['K_mean_snap']:.2f}")
# level profile check of the two total-KE methods
p1 = (0.5 * (m.ucomp_sq + m.vcomp_sq)).mean(['time', 'lon']).values; p2 = (0.5 * (s.ucomp**2 + s.vcomp**2)).mean(['time', 'lon']).values
w = np.cos(np.deg2rad(lat)); print('ISCA total KE by level (every 5th) sq/snap: ' + ' '.join(f'{a:.1f}/{b:.1f}' for a, b in zip(((p1 * w).sum(1) / w.sum())[::5], ((p2 * w).sum(1) / w.sum())[::5])))
for name, d in [('dino hybrid + A (uniform return)', 'smallJ_t85_validated_keheatU_t00off_sb81_gmIC_del_flux_0_khu'),
                ('dino hybrid, no return', 'smallJ_t85_validated_t00off_sb81_gmIC_del_flux_0_nokh'),
                ('dino hybrid, local keheat', 'smallJ_t85_validated_keheat_t00off_sb81_gmIC_del_flux_0'),
                ('dino sigma, keheat (KHEXT)', 'smallJ_t85_validated_keheat_t00off_del_flux_0_ext')]:
    ds = xr.open_mfdataset(sorted(glob.glob(f'{S}/{d}/*_chunk_*.nc'))[-60:], combine='by_coords')
    la = ds.lat.values
    kt = gm((0.5 * (ds.u**2 + ds.v**2)).mean(['time', 'lon']).compute().values, la)
    km = gm((0.5 * (ds.u.mean('time')**2 + ds.v.mean('time')**2)).mean('lon').compute().values, la)
    print(f'{name:34s} K_total_snap {kt:.2f}  K_mean_snap {km:.2f}  EKE {kt - km:.2f}  (n={ds.time.size})')
