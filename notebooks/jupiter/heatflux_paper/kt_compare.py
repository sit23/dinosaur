"""dino K_t (Young-Read, the filter's own formula, isca_heights, SI) on T5 snapshots vs Isca-del8's saved diff_t (time mean), by half level."""
import glob, sys, numpy as np, xarray as xr, jax
jax.config.update('jax_platform_name', 'cpu')
sys.path.insert(0, '../..'); import dinosaur; import dinosaur.vertical_diffusion as VD
I = '/home/links/sit204/isca_data_drag_full/small_giant_planet_t85_low_diss_consv_energy_drag_full_del_flux_0.0_del8'
m = xr.open_mfdataset(sorted(glob.glob(I + '/run*/atmos_3monthly.nc'))[-10:], combine='by_coords', decode_times=False)
lat = m.lat.values; w = np.cos(np.deg2rad(lat)); bk = np.atleast_2d(m.bk.values)[0]
dti = m.diff_t.mean(['time', 'lon']).values; dmi = m.diff_m.mean(['time', 'lon']).values  # [phalf, lat]
fs = sorted(glob.glob('/disca/share/sit204/dinosaur_runs/smallJ_t85_validated_vdiffD_keheatU_t00off_sb81_gmIC_del_flux_0_T5/*_chunk_*.nc'))[-6:]
d = xr.open_mfdataset(fs, combine='by_coords').isel(time=slice(None, None, 3))
R, g, cp = 3750.0, 7.77, 3750.0 / 0.3034
K = []
for i in range(d.time.size):
    x = d.isel(time=i)
    T = x.temperature.transpose('level', 'lon', 'lat').values.astype(np.float64); u = x.u.transpose('level', 'lon', 'lat').values; v = x.v.transpose('level', 'lon', 'lat').values
    ps = x.surface_pressure.transpose('lon', 'lat').values if 'surface_pressure' in x else 3e5 * np.ones(T.shape[1:])
    ph = bk[:, None, None] * ps[None]
    z = np.asarray(VD.isca_full_level_height(T, ph, R, g))
    K.append(np.asarray(VD.young_read_diffusivity(T, u, v, z, g, cp, tau=21600.0, small=1e-4)).mean(1))  # [n-1 interfaces, lat]
Kd = np.mean(K, 0)
print('interface(sigma)  dino K_t global mean | Isca diff_t | Isca diff_m   (m2/s)')
for k in range(0, len(bk) - 2, 3):
    gd = (Kd[k] * w).sum() / w.sum(); gi = (dti[k + 1] * w).sum() / w.sum(); gm = (dmi[k + 1] * w).sum() / w.sum()
    print(f'  {bk[k+1]:.4f} ({bk[k+1]*3:.2f} bar): {gd:8.1f} | {gi:8.1f} | {gm:8.1f}')
# Oracle: dino's formula applied to ISCA's own 10-d snapshots (time-mean of instantaneous K) vs Isca's saved diff_t
s = xr.open_mfdataset(sorted(glob.glob(I + '/run*/atmos_10day_inst.nc'))[-10:], combine='by_coords', decode_times=False).isel(time=slice(None, None, 6))
KI = []
for i in range(s.time.size):
    x = s.isel(time=i)
    T = x.temp.transpose('pfull', 'lon', 'lat').values.astype(np.float64); u = x.ucomp.transpose('pfull', 'lon', 'lat').values; v = x.vcomp.transpose('pfull', 'lon', 'lat').values
    ph = bk[:, None, None] * x.ps.transpose('lon', 'lat').values[None]
    z = np.asarray(VD.isca_full_level_height(T, ph, R, g)); KI.append(np.asarray(VD.young_read_diffusivity(T, u, v, z, g, cp, tau=21600.0, small=1e-4)).mean(1))
KI = np.mean(KI, 0)
print('ORACLE dino-formula on Isca snapshots vs Isca diff_t:')
for k in range(0, len(bk) - 2, 3):
    print(f'  {bk[k+1]*3:.2f} bar: {(KI[k]*w).sum()/w.sum():8.1f} | {(dti[k+1]*w).sum()/w.sum():8.1f}')
