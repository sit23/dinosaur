"""Is dinosaur's top-layer T equation theta-conserving for vertical motion?
Compare, per level at the pole rows, the T-form vertical terms
   A = kappa*T*omega/p (Durran 8.124) + (-sigma_dot dT/dsigma)   [dinosaur]
with the theta-form tendency implied by the same sigma_dot,
   B = (T/theta) * (-sigma_dot dtheta/dsigma) + kappa*T*(v.grad ln ps)   [continuous identity]
on diagE snapshots (Isca IC, drag everywhere + sponge, Isca kappa).
Large A - B at the top level only => discrete non-conservation of theta there.
python heatflux_paper/theta_consistency.py T1 [T2 ...]
"""
import glob, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); JUP = os.path.dirname(HERE)
sys.path.insert(0, JUP); sys.path.insert(0, os.path.dirname(os.path.dirname(JUP))); os.chdir(JUP)
import numpy as np, xarray as xr, dinosaur
from dinosaur import primitive_equations as pe
import jupiter_gcm_utils as jgu
units = dinosaur.scales.units
R0 = 25559e3 * units.m; OM = 1.0124e-4 / units.s
ps_ = pe.PrimitiveEquationsSpecs.from_si(radius_si=R0, angular_velocity_si=OM, gravity_acceleration_si=7.77 * units.m / units.s**2,
    scale=dinosaur.scales.Scale(R0, 1 / (2 * OM), 1 * units.kilogram, 1 * units.degK),
    ideal_gas_constant_si=3750.0 * units.J / units.kg / units.degK, kappa_si=0.3034 * units.dimensionless)
def bnds(n, h):
  b = np.zeros(n + 1); b[n] = 1.0
  for i in range(1, n): b[i] = np.exp(-h * (n - i) / n)
  return b
coords = dinosaur.coordinate_systems.CoordinateSystem(horizontal=dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=85, gaussian_nodes=64),
    vertical=dinosaur.sigma_coordinates.SigmaCoordinates(bnds(40, 4.5)))
_, ref_temps, orog = jgu.initial_state(coords, ps_, p0=3e5 * units.pascal)
dyn = jgu.build_model_equations('grey_radiation', coords, ps_, ref_temps, orog, 3e5 * units.pascal,
    drag_kwargs={'kf': 1 / (10 * units.day), 'sigma_b': 0.85, 'zero_eq_drag': False, 'rc': 0.84, 'do_energy_conserv_ray': True})[0]
tu = float(ps_.dimensionalize(1.0, units.s).magnitude); KD = 86400.0 / tu
kap = float(dyn.physics_specs.kappa)
sc = np.asarray(coords.vertical.centers); b = np.asarray(coords.vertical.boundaries)
ds = xr.open_mfdataset(sorted(glob.glob('runs/smallJ_t85_validated_del_flux_0_diagE_spinup/*_chunk_*.nc')), combine='by_coords')
for t in [float(x) for x in sys.argv[1:]]:
  s = ds.sel(time=t, method='nearest')
  g = lambda k: coords.horizontal.to_modal(s[k].transpose('level', 'lon', 'lat').values.astype(np.float32))
  st = pe.State(vorticity=g('vorticity') * tu, divergence=g('divergence') * tu, temperature_variation=g('temperature_variation'),
      log_surface_pressure=coords.horizontal.to_modal(s['log_surface_pressure'].transpose('surface', 'lon', 'lat').values.astype(np.float32)), sim_time=0.0)
  aux = pe.compute_diagnostic_state_sigma(state=st, coords=coords)
  T = np.asarray(aux.temperature_variation + dyn.T_ref)
  sd = np.asarray(aux.sigma_dot_full)  # interior interfaces, shape [n-1, ...]
  adi = np.asarray(kap * dyn._t_omega_over_sigma_sp(T, aux.u_dot_grad_log_sp + aux.divergence, aux.u_dot_grad_log_sp))
  ver = np.asarray(dyn._vertical_tendency(aux.sigma_dot_full, T))
  A = adi + ver
  th = T * sc[:, None, None] ** (-kap)  # theta up to the ps factor (horizontal ps variation ignored at the top)
  vth = np.asarray(dyn._vertical_tendency(aux.sigma_dot_full, th))
  B = (T / th) * vth + kap * T * np.asarray(aux.u_dot_grad_log_sp)
  for j, nm in ((-1, 'pole row 88.9'), (-2, 'row 87.5'), (-6, 'row ~82')):
    a = A[:3, :, j].mean(1) * KD; bb = B[:3, :, j].mean(1) * KD
    print(f't {float(s.time):.2f} {nm:14s} lvl0..2 T-form {np.round(a, 2).tolist()}  theta-form {np.round(bb, 2).tolist()}  diff {np.round(a - bb, 2).tolist()} K/day; sigma_dot(top-layer bottom) {sd[0, :, j].mean() * KD:+.2e}/day')
