"""Where is the eddy KE? Isca continuation snapshots vs dinosaur hybrid+A snapshots, same metric (u' = u - time mean)."""
import glob, numpy as np, xarray as xr
I = '/home/links/sit204/isca_data_drag_full/small_giant_planet_t85_low_diss_consv_energy_drag_full_del_flux_0.0_keext'
S = '/disca/share/sit204/dinosaur_runs/smallJ_t85_validated_keheatU_t00off_sb81_gmIC_del_flux_0_khu'
s = xr.open_mfdataset(sorted(glob.glob(I + '/run*/atmos_10day_inst.nc')), combine='by_coords', decode_times=False)
d = xr.open_mfdataset(sorted(glob.glob(S + '/*_chunk_*.nc'))[-60:], combine='by_coords')
p = s.pfull.values * 100; k = int(np.argmin(np.abs(p - 1e5)))
out = {}
for name, u, v, lev in [('Isca', s.ucomp, s.vcomp, 'pfull'), ('dino', d.u, d.v, 'level')]:
    u = u.isel({lev: k}).compute().values; v = v.isel({lev: k}).compute().values  # [time, lat, lon] or [time, lon, lat]
    if name == 'dino': u, v = u.transpose(0, 2, 1), v.transpose(0, 2, 1)
    up, vp = u - u.mean(0), v - v.mean(0)
    eke_lat = (0.5 * (up**2 + vp**2)).mean((0, 2))
    # zonal-wavenumber spectrum of the transient eddy KE (sum over m bins)
    U, V = np.fft.rfft(up, axis=2) / up.shape[2], np.fft.rfft(vp, axis=2) / vp.shape[2]
    E = (np.abs(U)**2 + np.abs(V)**2); E[..., 1:] *= 2; E = 0.5 * E.mean(0)  # [lat, m]
    lat = (s.lat if name == 'Isca' else d.lat).values; w = np.cos(np.deg2rad(lat))
    Em = (E * w[:, None]).sum(0) / w.sum()
    bands = [(0, 0), (1, 5), (6, 15), (16, 30), (31, 60), (61, 85), (86, 200)]
    out[name] = (lat, eke_lat, [Em[a:b + 1].sum() for a, b in bands])
    print(name, '1-bar transient EKE, global', round(float((eke_lat * w).sum() / w.sum()), 2), ' by zonal wavenumber m ' + '  '.join(f'{a}-{b}:{x:.2f}' for (a, b), x in zip(bands, out[name][2])))
la = out['Isca'][0]
for L in [0, 10, 20, 30, 40, 50, 60, 70, 80]:
    i = int(np.argmin(np.abs(la - L))); j = int(np.argmin(np.abs(out['dino'][0] - L)))
    print(f'lat {L:2d}N  EKE(1 bar) Isca {out["Isca"][1][i]:6.2f}  dino {out["dino"][1][j]:6.2f}')
