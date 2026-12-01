"""D68 sweep gate (i) (pre-registered): latest main chunk finite, T in 50-1000 K, pole-row (2 pole-most rows/hemisphere) area-weighted KE
share and truncation-edge (n > 80) KE share each < 10 %. Usage: sweep_gate1.py DEL_FLUX_SUFFIX... (e.g. 8_D68, 4_D68br)"""
import sys, glob, numpy as np, xarray as xr
import dinosaur
SH = dinosaur.spherical_harmonic
g = SH.Grid.construct(max_wavenumber=85, gaussian_nodes=64)
for d in sys.argv[1:]:
    f = sorted(glob.glob(f'/disca/share/sit204/dinosaur_runs/smallJ_t85_validated_vdiffD_keheatU_t00off_sb81_gmIC_del_flux_{d}/*_chunk_*.nc'))[-1]
    x = xr.open_dataset(f).isel(time=-1)
    T = x.temperature.values; u = x.u.transpose('level', 'lon', 'lat').values; v = x.v.transpose('level', 'lon', 'lat').values
    fin = all(np.isfinite(x[k].values).all() for k in ('u', 'v', 'temperature', 'vorticity', 'divergence'))
    w = np.cos(np.deg2rad(x.lat.values)); ke = 0.5 * (u**2 + v**2) * w; pole = np.r_[0:2, len(w) - 2:len(w)]
    pshare = ke[..., pole].sum() / ke.sum()
    zm = np.asarray(g.to_modal(x.vorticity.transpose('level', 'lon', 'lat').values)); dm = np.asarray(g.to_modal(x.divergence.transpose('level', 'lon', 'lat').values))
    n = np.asarray(g.modal_axes[1])[None, None, :] * np.ones(zm.shape); nn = np.maximum(n * (n + 1), 1)
    e = (np.abs(zm)**2 + np.abs(dm)**2) / nn; e[n == 0] = 0
    eshare = e[n > 80].sum() / e.sum()
    print(f'df{d} {f[-13:-3]} day {float(x.time):.0f}: finite {fin}; T {T.min():.1f}-{T.max():.1f} K; pole-row KE {100*pshare:.2f} %; n>80 KE {100*eshare:.3f} %; '
          f'PASS {fin and 50 < T.min() and T.max() < 1000 and pshare < 0.1 and eshare < 0.1}')
