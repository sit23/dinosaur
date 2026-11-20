"""Rotational vs divergent split of the 1-bar transient eddy KE, both codes, using the SAME dinosaur T85 transforms (unit radius;
the ratio is radius-independent). u' = snapshot minus 1,800-d time mean. clip=False throughout."""
import glob, sys, numpy as np, xarray as xr, jax, jax.numpy as jnp
sys.path.insert(0, '../..'); import dinosaur
SH = dinosaur.spherical_harmonic
g = SH.Grid.construct(max_wavenumber=85, gaussian_nodes=64)
_, sl = g.nodal_mesh; glat = np.rad2deg(np.arcsin(sl[0]))
I = '/home/links/sit204/isca_data_drag_full/small_giant_planet_t85_low_diss_consv_energy_drag_full_del_flux_0.0_keext'
S = '/disca/share/sit204/dinosaur_runs/smallJ_t85_validated_keheatU_t00off_sb81_gmIC_del_flux_0_khu'
s = xr.open_mfdataset(sorted(glob.glob(I + '/run*/atmos_10day_inst.nc')), combine='by_coords', decode_times=False)
d = xr.open_mfdataset(sorted(glob.glob(S + '/*_chunk_*.nc'))[-60:], combine='by_coords')
k = int(np.argmin(np.abs(s.pfull.values * 100 - 1e5)))
w = np.cos(np.deg2rad(glat))
@jax.jit
def split(u, v):
    vo, dv = SH.uv_nodal_to_vor_div_modal(g, u, v, clip=False)
    ur, vr = SH.vor_div_to_uv_nodal(g, vo, jnp.zeros_like(dv), clip=False)
    ud, vd = SH.vor_div_to_uv_nodal(g, jnp.zeros_like(vo), dv, clip=False)
    return 0.5 * (u**2 + v**2), 0.5 * (ur**2 + vr**2), 0.5 * (ud**2 + vd**2)
for name, u, v, lev in [('Isca', s.ucomp, s.vcomp, 'pfull'), ('dino hybrid+A', d.u, d.v, 'level')]:
    u = u.isel({lev: k}).compute().values.astype(np.float64); v = v.isel({lev: k}).compute().values.astype(np.float64)
    lat = (s.lat if name == 'Isca' else d.lat).values
    if name == 'Isca': u, v = u.transpose(0, 2, 1), v.transpose(0, 2, 1)   # -> [time, lon, lat]
    assert np.allclose(lat, glat, atol=1e-3), 'grid mismatch'
    up, vp = u - u.mean(0), v - v.mean(0)
    tot = rot = div = 0.0
    for t in range(up.shape[0]):
        a, b, c = split(jnp.asarray(up[t]), jnp.asarray(vp[t]))
        tot += float((np.asarray(a).mean(0) * w).sum() / w.sum()); rot += float((np.asarray(b).mean(0) * w).sum() / w.sum()); div += float((np.asarray(c).mean(0) * w).sum() / w.sum())
    n = up.shape[0]
    print(f'{name:14s} 1-bar transient EKE {tot/n:6.2f}  rotational {rot/n:6.2f}  divergent {div/n:6.2f}  (div fraction {div/tot:.0%}; n={n})')
