"""Time-mean temperature budget of the TOP model levels at high latitudes in the
equilibrium drag-everywhere + sponge run (dinosaur kappa/cp), split into:
  adiabatic   kappa * T * omega/p   (full T, full divergence; Durran 8.124 discretisation)
  vertical    -sigma_dot dT/dsigma  (full T)
  horizontal  remainder of the total dynamics tendency (explicit + implicit)
plus radiation, convection, drag, sponge heating and the T filter.
python heatflux_paper/toplevel_budget.py [N_SNAPSHOTS]
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
JUP = os.path.dirname(HERE)
sys.path.insert(0, JUP)
sys.path.insert(0, os.path.dirname(os.path.dirname(JUP)))
os.chdir(JUP)
import numpy as np
import xarray as xr
import dinosaur
import dinosaur.rayleigh_bottom_drag
from dinosaur import primitive_equations as pe
import jupiter_gcm_utils as jgu

units = dinosaur.scales.units
N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
RUN = 'runs/grey_radiation_t85_drag_zeroeq_iscagrid_iscaIC_3bar_del_flux_0.0_DRAGFULL_SPONGE_TEST'
R0 = 25559e3 * units.m; OM = 1.0124e-4 / units.s
ps_ = pe.PrimitiveEquationsSpecs.from_si(radius_si=R0, angular_velocity_si=OM,
                                         gravity_acceleration_si=7.77 * units.m / units.s**2,
                                         scale=dinosaur.scales.Scale(R0, 1 / (2 * OM), 1 * units.kilogram, 1 * units.degK))


def bnds(n, h):
  b = np.zeros(n + 1); b[n] = 1.0
  for i in range(1, n):
    b[i] = np.exp(-h * (n - i) / n)
  return b


coords = dinosaur.coordinate_systems.CoordinateSystem(
    horizontal=dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=85, gaussian_nodes=64),
    vertical=dinosaur.sigma_coordinates.SigmaCoordinates(bnds(40, 4.5)))
_, ref_temps, orog = jgu.initial_state(coords, ps_, p0=3e5 * units.pascal)
DRAG = {'kf': 1 / (10 * units.day), 'sigma_b': 0.85, 'zero_eq_drag': False, 'rc': 0.84, 'do_energy_conserv_ray': True}
eqs = list(jgu.build_model_equations('grey_radiation', coords, ps_, ref_temps, orog, 3e5 * units.pascal, drag_kwargs=DRAG))
dyn = eqs[0]
nodal = lambda x: np.asarray(coords.horizontal.to_nodal(x))
tu = float(ps_.dimensionalize(1.0, units.s).magnitude)
KD = 86400.0 / tu  # nondim tendency -> K/day (temperature scale 1 K)
_, sin_lat = coords.horizontal.nodal_mesh
lat = np.rad2deg(np.arcsin(sin_lat[0]))
b = np.asarray(coords.vertical.boundaries)
fs = sorted(glob.glob(f'{RUN}/*_chunk_*.nc'))[-max(1, N // 5):]
ds = xr.open_mfdataset(fs, combine='by_coords')
acc = {}
n = 0
for t in ds.time.values[-N:]:
  s = ds.sel(time=t)
  g = lambda k: coords.horizontal.to_modal(s[k].transpose('level', 'lon', 'lat').values.astype(np.float32))
  st = pe.State(vorticity=g('vorticity') * tu, divergence=g('divergence') * tu,
                temperature_variation=g('temperature_variation'),
                log_surface_pressure=coords.horizontal.to_modal(
                    s['log_surface_pressure'].transpose('surface', 'lon', 'lat').values.astype(np.float32)),
                sim_time=0.0)
  aux = pe.compute_diagnostic_state_sigma(state=st, coords=coords)
  T_full = aux.temperature_variation + dyn.T_ref
  adi = np.asarray(dyn.physics_specs.kappa * dyn._t_omega_over_sigma_sp(
      T_full, aux.u_dot_grad_log_sp + aux.divergence, aux.u_dot_grad_log_sp))
  vert = np.asarray(dyn._vertical_tendency(aux.sigma_dot_full, T_full))
  tot = nodal(dyn.explicit_terms(st).temperature_variation) + nodal(dyn.implicit_terms(st).temperature_variation)
  terms = dict(total_dyn=tot, adiabatic=adi, vertical=vert, horizontal=tot - adi - vert)
  for nm, e in zip(['radiation', 'convection', 'drag'], eqs[1:]):
    terms[nm] = nodal(e.explicit_terms(st).temperature_variation)
  terms['T'] = np.asarray(T_full)
  terms['sigma_dot'] = np.asarray(aux.sigma_dot_full)
  for k, v in terms.items():
    acc[k] = acc.get(k, 0.0) + v.mean(1)  # zonal mean -> (level, lat)
  n += 1
print(f'{RUN}: {n} snapshots, days {float(ds.time.values[-N]):.0f}-{float(ds.time.values[-1]):.0f}; '
      f'K/day (zonal & time mean; sponge heating ~0.3 K/day not included)')
for la in (0, 60, 75, 85, 88.9):
  j = int(np.argmin(np.abs(lat - la)))
  print(f'lat {lat[j]:5.1f}')
  for k in range(3):
    row = ' '.join(f'{nm} {acc[nm][k, j] / n * KD:+7.2f}' for nm in
                   ('total_dyn', 'adiabatic', 'vertical', 'horizontal', 'radiation', 'convection'))
    sd = acc['sigma_dot'][k + 1, j] / n if acc['sigma_dot'].shape[0] > k + 1 else np.nan
    print(f'   level {k} (sigma {0.5 * (b[k] + b[k + 1]):.4f}) T {acc["T"][k, j] / n:6.1f} K | {row} | sigma_dot(lower bnd) {sd:+.2e}')
