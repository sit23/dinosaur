"""Polar KE spectra and KE flux with the estimator of Siegelman et al. 2022 (Nature Phys. 18:357, Methods "Spectral methods"),
shared by greyrad (dinosaur) and jpoles (Juno/JIRAM winds) so model and observations are like-for-like.

Estimator, on a regular Cartesian (polar-orthographic) box with spacing dx (km):
  1. linear detrend of u, v along both axes (no window, no mirroring), as in their code for KE spectra and flux;
  2. Butterworth low-pass of u, v (order 1, cutoff BUTTER_KM, default 250 km), applied in Fourier space; mean removed;
  3. 2D FFT; isotropic wavenumber k = sqrt(kx^2 + ky^2) (cycles/km); azimuthal binning with dk = 1/(box length);
     E(k) normalised so sum_k E(k) dk = box-mean (u^2 + v^2)/2  [m^2/s^2 per cpkm];
  4. KE flux Pi(k) = -sum_{k' <= k} T(k'), T = -Re[u_hat* (u.grad u)_hat + v_hat* (u.grad v)_hat], gradients spectral on the
     mirrored field. Positive Pi = downscale (towards larger k). Units W/kg.
Library: spectra(U, V, dx_km, butter_km=250) -> dict(k, E, Pi, ke). The box must contain no NaN.
CLI, observations:  python polar_spectra.py obs FILE.npz I0 I1 J0 J1 DX_KM OUT.npz     (keys U, V; box rows I0:I1, cols J0:J1)
CLI, dinosaur:      python polar_spectra.py model RUN_DIR OUT.npz [HALF_WIDTH_KM=7000] [DX_KM=100] [P_BAR=1.0] [NFILES=10] [HEMI=N]
  Model winds: u, v rebuilt from saved zeta, delta with clip=False, rotated to map-frame components (smooth across the pole),
  interpolated (bilinear in lat/lon, pole row added) onto the orthographic box. Model radius 25,559 km (small Jupiter):
  scales are physical km. Scales below ~2 x model grid spacing (T85: ~1,250 km) are not resolved."""
import sys, numpy as np

def _butter(kx, ky, butter_km):
  if not butter_km: return 1.0
  k = np.sqrt(kx ** 2 + ky ** 2); return 1.0 / np.sqrt(1.0 + (k * butter_km) ** 2)   # order 1, cutoff 1/butter_km cpkm

def _mirror(f):
  top = np.concatenate([f, f[:, ::-1]], axis=1)
  return np.concatenate([top, top[::-1, :]], axis=0)

def _detrend_both(f):  # linear detrend along y then x, as jf.detrend_data(..., detrend='Both') in Siegelman's code
  from scipy.signal import detrend
  return detrend(detrend(f, axis=0, type='linear'), axis=1, type='linear')

def spectra(U, V, dx_km, butter_km=250.0, mirror=False):
  """Default = Siegelman's KE-spectrum/flux path (moist_convection.py l.190-206): detrend 'Both', Butterworth, FFT of the
  box itself (no window, no mirroring). mirror=True uses the doubly-periodic mirror extension (their path for vorticity/
  divergence only); with scalar mirroring the advective transfer is identically zero, so Pi is not meaningful then."""
  if np.isnan(U).any() or np.isnan(V).any(): raise ValueError('box contains NaN')
  if mirror: u, v = _mirror(np.asarray(U, float)), _mirror(np.asarray(V, float))
  else: u, v = _detrend_both(np.asarray(U, float)), _detrend_both(np.asarray(V, float))
  Ny, Nx = u.shape
  kx = np.fft.fftfreq(Nx, d=dx_km)[None, :]; ky = np.fft.fftfreq(Ny, d=dx_km)[:, None]      # cycles/km
  H = _butter(kx, ky, butter_km)
  uh = np.fft.fft2(u) * H; vh = np.fft.fft2(v) * H
  uh[0, 0] = 0; vh[0, 0] = 0                                                                  # remove the mean
  uf, vf = np.fft.ifft2(uh).real, np.fft.ifft2(vh).real
  ik = 2j * np.pi / 1e3                                                                        # d/dx in 1/m for k in cpkm
  dudx, dudy = np.fft.ifft2(ik * kx * uh).real, np.fft.ifft2(ik * ky * uh).real
  dvdx, dvdy = np.fft.ifft2(ik * kx * vh).real, np.fft.ifft2(ik * ky * vh).real
  au, av = np.fft.fft2(uf * dudx + vf * dudy), np.fft.fft2(uf * dvdx + vf * dvdy)
  n2 = float(Nx * Ny) ** 2
  e2 = 0.5 * (abs(uh) ** 2 + abs(vh) ** 2) / n2                                                # sums to mean KE
  t2 = -(np.conj(uh) * au + np.conj(vh) * av).real / n2                                        # KE tendency density, W/kg
  K = np.sqrt(kx ** 2 + ky ** 2); dk = 1.0 / (max(Nx, Ny) * dx_km)
  kb = np.arange(0, K.max() + dk, dk); idx = np.digitize(K.ravel(), kb) - 1
  E = np.bincount(idx, e2.ravel(), minlength=len(kb)) / dk
  T = np.bincount(idx, t2.ravel(), minlength=len(kb))
  kc = kb + dk / 2
  kmax = 0.5 / dx_km                                                                           # Nyquist along an axis
  keep = kc <= kmax
  return dict(k=kc[keep], E=E[keep], Pi=-np.cumsum(T)[keep], T=T[keep], ke=float(e2.sum()), sumT=float(T.sum()))

def model_box(run, half_km=7000.0, dx_km=100.0, pbar=1.0, nfiles=10, hemi='N'):
  import glob, xarray as xr, dinosaur
  from scipy.interpolate import RegularGridInterpolator
  A = 25559e3
  g = None
  x = np.arange(-half_km, half_km, dx_km) + dx_km / 2; X, Y = np.meshgrid(x, x)                # km, rows = y
  r = np.hypot(X, Y) / (A / 1e3); lam = np.arctan2(X, -Y)                                      # orthographic: r = a cos(lat)
  latq = np.rad2deg(np.arccos(np.clip(r, 0, 1))) * (1 if hemi == 'N' else -1)
  out = []
  for f in sorted(glob.glob(f'{run}/*_chunk_*.nc'))[-nfiles:]:
    ds = xr.open_dataset(f)
    b = np.asarray(ds.attrs['boundaries']); sig = np.r_[b[1] / np.e, (b[2:] - b[1:-1]) / np.log(b[2:] / b[1:-1])]
    k = int(np.argmin(abs(sig * 3 - pbar))); s = ds.isel(time=-1, level=k)
    if g is None: g = dinosaur.spherical_harmonic.Grid.construct(max_wavenumber={128: 85, 256: 170}[ds.sizes['lat']], gaussian_nodes=ds.sizes['lat'] // 2)
    z = g.to_modal(s.vorticity.transpose('lon', 'lat').values.astype(np.float64))
    d = g.to_modal(s.divergence.transpose('lon', 'lat').values.astype(np.float64))
    u, v = (np.asarray(q) * A for q in dinosaur.spherical_harmonic.vor_div_to_uv_nodal(g, z, d, clip=False))   # [lon, lat]
    lon = np.deg2rad(ds.lon.values); lat = ds.lat.values
    L = lon[:, None]; sgn = 1 if hemi == 'N' else -1
    Um = u * np.cos(L) - sgn * v * np.sin(L); Vm = u * np.sin(L) + sgn * v * np.cos(L)         # map-frame components
    if hemi == 'N': lat2 = np.r_[lat, 90.0]; Um = np.c_[Um, np.full(len(lon), Um[:, -1].mean())]; Vm = np.c_[Vm, np.full(len(lon), Vm[:, -1].mean())]
    else: lat2 = np.r_[-90.0, lat]; Um = np.c_[np.full(len(lon), Um[:, 0].mean()), Um]; Vm = np.c_[np.full(len(lon), Vm[:, 0].mean()), Vm]
    lon2 = np.r_[lon, lon[0] + 2 * np.pi]; Um = np.r_[Um, Um[:1]]; Vm = np.r_[Vm, Vm[:1]]
    pts = np.c_[np.mod(lam, 2 * np.pi).ravel(), latq.ravel()]
    UU = RegularGridInterpolator((lon2, lat2), Um)(pts).reshape(X.shape)
    VV = RegularGridInterpolator((lon2, lat2), Vm)(pts).reshape(X.shape)
    out.append((UU, VV, float(ds.time[-1]), sig[k] * 3))
  return out

if __name__ == '__main__':
  mode = sys.argv[1]
  if mode == 'obs':
    f, i0, i1, j0, j1, dx, o = sys.argv[2], *map(int, sys.argv[3:7]), float(sys.argv[7]), sys.argv[8]
    d = np.load(f); r = spectra(d['U'][i0:i1, j0:j1], d['V'][i0:i1, j0:j1], dx)
    np.savez(o, **r); print(f'{f}: box {i1-i0}x{j1-j0} at {dx} km; KE {r["ke"]:.1f} m2/s2; sum T {r["sumT"]:+.2e} W/kg (should be ~0)')
  else:
    run, o = sys.argv[2], sys.argv[3]; ex = sys.argv[4:] + [None] * 5
    half = float(ex[0] or 7000); dx = float(ex[1] or 100); pbar = float(ex[2] or 1.0); nf = int(ex[3] or 10); hemi = ex[4] or 'N'
    boxes = model_box(run, half, dx, pbar, nf, hemi)
    rs = [spectra(U, V, dx) for U, V, _, _ in boxes]
    np.savez(o, k=rs[0]['k'], E=np.mean([r['E'] for r in rs], 0), Pi=np.mean([r['Pi'] for r in rs], 0),
             ke=np.mean([r['ke'] for r in rs]), level_bar=boxes[0][3], nsnap=len(rs))
    print(f'{run.rstrip("/").split("/")[-1]}: {len(rs)} snapshots at {boxes[0][3]:.2f} bar; box KE {np.mean([r["ke"] for r in rs]):.2f} m2/s2; max|sum T| {max(abs(r["sumT"]) for r in rs):.1e} W/kg')
