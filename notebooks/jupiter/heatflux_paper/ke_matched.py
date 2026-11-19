"""Matched KE metric: KE of the TIME-MEAN flow 0.5(ubar^2+vbar^2) over a window (Isca saves 90-d means, dinosaur 10-d snapshots),
plus the zonal-mean part 0.5[ubar]^2, the snapshot KE (dinosaur only), u_eq and the 1-bar jet peaks. Run from notebooks/jupiter."""
import glob, numpy as np, xarray as xr
S = '/disca/share/sit204/dinosaur_runs'
OLD = '/home/links/sit204/project_specific_codes/google_dinosaur/dinosaur/.claude/worktrees/greyrad-iscaIC/notebooks/jupiter/runs/smallJ_t85_validated_gmIC_del_flux_0'
ISCA = '/home/links/sit204/isca_data_drag_full/small_giant_planet_t85_low_diss_consv_energy_drag_full_del_flux_0.0'
RUNS = [('Isca drag_full', ISCA, 1800), ('sigma 13 Nov (no kh)', OLD, 1800),
        ('sigma fix-only _br', f'{S}/smallJ_t85_validated_t00off_del_flux_0_br', 1000),
        ('sigma keheat KHEXT', f'{S}/smallJ_t85_validated_keheat_t00off_del_flux_0_ext', 1800),
        ('SB81 keheat', f'{S}/smallJ_t85_validated_keheat_t00off_sb81_gmIC_del_flux_0', 1800),
        ('SB81 no keheat NOKH', f'{S}/smallJ_t85_validated_t00off_sb81_gmIC_del_flux_0_nokh', 1800),
        ('SB81 uniform KHU', f'{S}/smallJ_t85_validated_keheatU_t00off_sb81_gmIC_del_flux_0_khu', 1800)]
def cm(f, lat):
    w = np.cos(np.deg2rad(lat)); return float((f * w).sum() / w.sum())
print(f"{'run':22s} {'win':>5} {'KE snap':>7} {'KE tmean':>8} {'KE [u]':>7} {'u_eq':>6} {'1-bar jets >0 (lat:u), 0-70N':s}")
for name, d, win in RUNS:
    if 'isca_data' in d:
        n = win // 180
        ds = xr.open_mfdataset(sorted(glob.glob(d + '/run*/atmos_3monthly.nc'))[-n:], combine='by_coords', decode_times=False)
        u, v, lev, snap = ds.ucomp, ds.vcomp, 'pfull', np.nan
        p = ds.pfull.values * 100
    else:
        fs = sorted(glob.glob(d + '/*_chunk_*.nc'))[-(win // 30):]
        ds = xr.open_mfdataset(fs, combine='by_coords'); u, v, lev = ds.u, ds.v, 'level'
        lat = ds.lat.values
        snap = cm((0.5 * (u**2 + v**2)).mean(['time', 'lon', lev]).compute().values, lat)
        p = None
    lat = ds.lat.values
    ub, vb = u.mean('time').compute(), v.mean('time').compute()
    ktm = cm((0.5 * (ub**2 + vb**2)).mean(['lon', lev]).values, lat)
    uz = ub.mean('lon')
    kz = cm((0.5 * uz**2).mean(lev).values, lat)
    if p is None:  # dinosaur levels match Isca's 40 levels by index
        k1 = KI
    else:
        KI = k1 = int(np.argmin(np.abs(p - 1e5)))
    u1 = uz.isel({lev: k1}).values
    jets = [(lat[i], u1[i]) for i in range(1, len(lat) - 1) if 0 < lat[i] < 70 and u1[i] > 0 and u1[i] >= u1[i - 1] and u1[i] >= u1[i + 1]]
    print(f"{name:22s} {win:5d} {snap:7.2f} {ktm:8.2f} {kz:7.2f} {u1[np.argmin(np.abs(lat))]:6.1f}  " + ' '.join(f'{a:.0f}:{b:.1f}' for a, b in jets))
