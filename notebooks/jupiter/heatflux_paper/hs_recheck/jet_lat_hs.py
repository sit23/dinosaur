"""Per-hemisphere fitted jet latitude (reviewer round 1): time-mean [ū] at the Isca jet level (~250 hPa, level 14) and mass-weighted
vertical mean; jet latitude = vertex of a quadratic fit through the max and its two neighbours, per hemisphere. Days 200-1,200."""
import glob, numpy as np, xarray as xr
I = '/home/links/sit204/isca_data_ls_recheck/held_suarez_t42_ke_recheck'; S = '/disca/share/sit204/dinosaur_runs'
dsig = np.diff(np.load('heatflux_paper/hs_recheck/isca_hs_bk25.npy'))
def jet(u, lat):
    out = []
    for hemi in (lat < 0, lat > 0):
        la, uu = lat[hemi], u[hemi]; i = int(np.argmax(uu)); i = min(max(i, 1), len(la) - 2)
        c = np.polyfit(la[i - 1:i + 2], uu[i - 1:i + 2], 2); out.append((-c[1] / (2 * c[0]), np.polyval(c, -c[1] / (2 * c[0]))))
    return out
s = xr.open_mfdataset(sorted(glob.glob(I + '/run*/atmos_5day_inst.nc')), combine='by_coords', decode_times=False)
t = s.time.values - s.time.values.min() + 5; ui = s.ucomp.sel(time=s.time[t > 200]).mean(['time', 'lon']).values; lat = s.lat.values
res = {'Isca': ui}
for v in ['H1', 'H3']:
    d = xr.open_mfdataset(sorted(glob.glob(f'{S}/hs_recheck_t42_{v}/*_chunk_*.nc')), combine='by_coords'); d = d.sel(time=d.time[d.time.values.astype(float) > 200])
    res[v] = d.u.mean(['time', 'lon']).transpose('level', 'lat').values
for name, u in res.items():
    a = jet(u[13], lat); b = jet((u * dsig[:, None]).sum(0) / dsig.sum(), lat)
    print(f"{name}: 250 hPa jets SH {a[0][0]:.1f}° ({a[0][1]:.1f} m/s), NH {a[1][0]:.1f}° ({a[1][1]:.1f});  mass-weighted column jets SH {b[0][0]:.1f}°, NH {b[1][0]:.1f}°")
