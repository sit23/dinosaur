"""Global KE spectra and spectral fluxes, as in Young & Read 2017 (Nature Phys. 13, 1135; their eqs 2-5).
For each snapshot at one level (default ~0.7 bar, the cloud-tracking level), from the saved zeta, delta (SI, nodal):
  E_n (total, eddy m != 0, rotational, divergent); energy flux Pi_E(n) and enstrophy flux Pi_Z(n) of the non-divergent flow
  (total and eddy-eddy). Positive flux = towards higher n (downscale). Normalisation: sum_n E_n = global-mean (u^2+v^2)/2,
  calibrated numerically against Gauss-weighted u, v rebuilt with clip=False.
Writes an .npz (n, L_km, means over snapshots) and prints a summary. Physical scale L = 2*pi*a/n with a = 25,559 km (model).
python ke_spectra.py RUN_DIR OUT.npz [START END STEP] [P_BAR]"""
import glob, sys, numpy as np, xarray as xr, dinosaur
run, out = sys.argv[1], sys.argv[2]
a0, b0, st = (int(x) for x in sys.argv[3:6]) if len(sys.argv) > 5 else (-10, None, 1)
pbar = float(sys.argv[6]) if len(sys.argv) > 6 else 0.7
A = 25559e3
g = dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=85, gaussian_nodes=64, radius=1.0)
M, N = g.modal_axes; MM, NN = np.meshgrid(M, N, indexing='ij'); NN = np.broadcast_to(N[None, :], g.modal_shape); MM = np.broadcast_to(np.asarray(M)[:, None], g.modal_shape)
nb = 87; L = np.arange(nb); inv = np.where(L > 0, 1.0 / np.maximum(L * (L + 1), 1), 0.0)
_, sin_lat = g.nodal_axes
x, gw = np.polynomial.legendre.leggauss(len(sin_lat)); gw = gw[np.argsort(x)]
def gmean(f):  # global mean of a nodal [lon, lat] field
  return float((f.mean(0) * gw).sum() / gw.sum())
def bins(c, d=None):  # sum over m of c*d per total wavenumber n
  return np.bincount(NN.ravel(), (c * (c if d is None else d)).ravel(), minlength=nb)
def uv(z, dv):
  u, v = dinosaur.spherical_harmonic.vor_div_to_uv_nodal(g, z, dv, clip=False); return np.asarray(u), np.asarray(v)
def transfer(z, eddy_only=False):  # -div(zeta v_psi) projected on zeta, per n (non-divergent flow, relative vorticity)
  zz = z * (MM != 0) if eddy_only else z
  u, v = uv(zz, zz * 0); zn = np.asarray(g.to_nodal(zz))
  _, dz = dinosaur.spherical_harmonic.uv_nodal_to_vor_div_modal(g, zn * u, zn * v, clip=False)
  dz = -np.asarray(dz)
  if eddy_only: dz = dz * (MM != 0)
  return bins(zz, dz)
fs = sorted(glob.glob(f'{run}/*_chunk_*.nc'))[a0:b0:st]
acc = {k: 0 for k in ('E', 'Ee', 'Er', 'Ed', 'J', 'Jee')}; cal = []; ns = 0
for f in fs:
  ds = xr.open_dataset(f)
  b = np.asarray(ds.attrs['boundaries']); sig = np.r_[b[1] / np.e, (b[2:] - b[1:-1]) / np.log(b[2:] / b[1:-1])]
  k = int(np.argmin(abs(sig * 3 - pbar)))
  s = ds.isel(time=-1, level=k)
  z = np.asarray(g.to_modal(s.vorticity.transpose('lon', 'lat').values.astype(np.float64)))   # 1/s, unit sphere
  dv = np.asarray(g.to_modal(s.divergence.transpose('lon', 'lat').values.astype(np.float64)))
  er, ed = bins(z) * inv, bins(dv) * inv
  u, v = uv(z, dv); ke = gmean(0.5 * (u ** 2 + v ** 2)) * A ** 2   # m2/s2
  c = ke / (er + ed).sum(); cal.append(c)
  ze = z * (MM != 0); de = dv * (MM != 0)
  acc['E'] += c * (er + ed); acc['Er'] += c * er; acc['Ed'] += c * ed; acc['Ee'] += c * (bins(ze) + bins(de)) * inv
  acc['J'] += 2 * c * transfer(z); acc['Jee'] += 2 * c * transfer(z, True); ns += 1   # dE/dt = 2c sum(zeta zeta_t)/(n(n+1))
m = {k: v / ns for k, v in acc.items()}
# J is in (1/s) * c units of zeta^2/s -> enstrophy transfer per n; energy transfer I_n = J_n / (n(n+1)) on the unit sphere times A^2 handled by c
I, Iee = m['J'] * inv, m['Jee'] * inv          # energy transfer, m2/s3 = W/kg (c carries A^2)
PiE = -np.cumsum(I); PiEee = -np.cumsum(Iee)  # flux through n+1/2, positive downscale
PiZ = -np.cumsum(m['J']) / A ** 2             # 1/s3
Lkm = np.where(L > 0, 2 * np.pi * A / np.maximum(L, 1) / 1e3, np.inf)
np.savez(out, n=L, L_km=Lkm, **m, I=I, PiE=PiE, PiEee=PiEee, PiZ=PiZ, level=k, sigma=sig[k], nsnap=ns, cal=np.array(cal))
print(f'{run.rstrip("/").split("/")[-1]}: {ns} snapshots, level {k} ({sig[k]*3:.2f} bar); calibration c spread {np.std(cal)/np.mean(cal):.1e}')
print(f'  KE {m["E"].sum():.2f} m2/s2 (eddy {m["Ee"].sum():.2f}, divergent {m["Ed"].sum():.3f})')
def slope(e, n1, n2):
  i = np.arange(n1, n2 + 1); return np.polyfit(np.log(i), np.log(e[i]), 1)[0]
print(f'  eddy-spectrum slopes: n 5-15 {slope(m["Ee"],5,15):+.2f}; 20-40 {slope(m["Ee"],20,40):+.2f}; 40-70 {slope(m["Ee"],40,70):+.2f}  (Y&R: flat, then -5/3)')
for nn in (5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80):
  print(f'  n={nn:3d} (L {Lkm[nn]:6.0f} km): E {m["E"][nn]:.3e}  Ee {m["Ee"][nn]:.3e}  PiE {PiE[nn]:+.2e}  PiE_ee {PiEee[nn]:+.2e} W/kg  PiZ {PiZ[nn]:+.2e} 1/s3')
