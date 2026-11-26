"""Score grey-radiation runs vs the Isca drag_full continuation (GR-12 definitions; lvl and dσ-mass weighting; cos-lat). Last 1,800 d."""
import glob, sys, numpy as np, xarray as xr
import os; I = os.environ.get('ISCA_REF', '/home/links/sit204/isca_data_drag_full/small_giant_planet_t85_low_diss_consv_energy_drag_full_del_flux_0.0_keext'); S = '/disca/share/sit204/dinosaur_runs/'
m = xr.open_mfdataset(sorted(glob.glob(I + '/run*/atmos_3monthly.nc'))[-10:], combine='by_coords', decode_times=False)
lat = m.lat.values; w = np.cos(np.deg2rad(lat)); dsig = np.diff(np.atleast_2d(m.bk.values)[0]); p = m.pfull.values; k1 = int(np.argmin(np.abs(p * 100 - 1e5))); below = p > 160
def red(f):
    h = (f * w).sum(-1) / w.sum(); return float(h.mean()), float((h * dsig).sum() / dsig.sum())
iT = red((0.5 * (m.ucomp_sq + m.vcomp_sq)).mean(['time', 'lon']).values); iM = red((0.5 * (m.ucomp.mean('time')**2 + m.vcomp.mean('time')**2)).mean('lon').values)
Ti = m.temp.mean(['time', 'lon']).values; ui = m.ucomp.mean(['time', 'lon']).values
print(f"Isca: total {iT[0]:.2f}/{iT[1]:.2f} mean {iM[0]:.2f}/{iM[1]:.2f} eddy {iT[0]-iM[0]:.2f}/{iT[1]-iM[1]:.2f} u_eq {ui[k1, np.argmin(abs(lat))]:.1f}")
for name in sys.argv[1:]:
    fs = sorted(glob.glob(S + name + '/*_chunk_*.nc'))[-60:]; d = xr.open_mfdataset(fs, combine='by_coords')
    u = d.u.transpose('time', 'level', 'lat', 'lon').compute().values; v = d.v.transpose('time', 'level', 'lat', 'lon').compute().values
    T = red((0.5 * (u**2 + v**2)).mean((0, 3))); M = red((0.5 * (u.mean(0)**2 + v.mean(0)**2)).mean(-1))
    um = u.mean((0, 3)); Td = d.temperature.mean(['time', 'lon']).transpose('level', 'lat').compute().values
    half = u.shape[0] // 2; E = []
    for a, b in [(0, half), (half, u.shape[0])]:
        tt = red((0.5 * (u[a:b]**2 + v[a:b]**2)).mean((0, 3))); mm = red((0.5 * (u[a:b].mean(0)**2 + v[a:b].mean(0)**2)).mean(-1)); E.append((tt[0] - mm[0]) / (iT[0] - iM[0]))
    f2 = sorted(glob.glob(S + name + '/*_chunk_*.nc'))[-34:]; d2 = xr.open_mfdataset(f2, combine='by_coords')
    ks = (((0.5 * (d2.u**2 + d2.v**2)).mean(['lon', 'level']) * w).sum('lat') / w.sum()).compute()
    tr = np.polyfit(d2.time.values.astype(float), ks.values, 1)[0] * 1000 / float(ks.mean()) * 100
    print(f"{name[-14:]}: total {T[0]:.2f}/{T[1]:.2f} mean {M[0]:.2f}/{M[1]:.2f} EDDY {T[0]-M[0]:.2f}/{T[1]-M[1]:.2f} | eddy/Isca {(T[0]-M[0])/(iT[0]-iM[0]):.2f}/{(T[1]-M[1])/(iT[1]-iM[1]):.2f} (halves {E[0]:.2f}, {E[1]:.2f}) mean/Isca {M[0]/iM[0]:.2f}/{M[1]/iM[1]:.2f} | u_eq {um[k1, np.argmin(abs(d.lat.values))]:.1f} | Tzm RMS<sponge {np.sqrt(np.mean((Td[below]-Ti[below])**2)):.2f} K | trend {tr:+.1f} %/1000 d | nan {bool(np.isnan(u).any())}")
