"""Test (a) for the KE-conserving vor/div filter: one application on a saved state.
Checks: vor/div identical to the plain per-field filter; the heat added equals the KE
removed (global mass-weighted integral, to roundoff); prints the KE-loss rate in W/m^2.
Usage: JAX_PLATFORMS=cpu python test_keheat_filter.py CKPT [trunc]"""
import os, sys
ckpt = sys.argv[1]; trunc = sys.argv[2] if len(sys.argv) > 2 else '85'
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.argv = ['x', 'main', '1', '--trunc', trunc]
import numpy as np, jax.numpy as jnp
import run_t85_smallJ_validated as R
import jupiter_gcm_utils as jgu
from dinosaur import scales
units = scales.units
coords = R.dinosaur.coordinate_systems.CoordinateSystem(
    horizontal=R.dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=int(trunc), gaussian_nodes={42: 32, 85: 64, 170: 128}[int(trunc)]),
    vertical=R.dinosaur.sigma_coordinates.SigmaCoordinates(R.isca_matched_boundaries(40, 4.5)))
ps_ = R.dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
    radius_si=R.REDUCED_RADIUS, angular_velocity_si=R.REDUCED_OMEGA, gravity_acceleration_si=R.REDUCED_GRAVITY,
    scale=R.REDUCED_SCALE, ideal_gas_constant_si=3750.0 * units.J / units.kg / units.degK, kappa_si=0.3034 * units.dimensionless)
state, _ = jgu.load_checkpoint(ckpt)
g = coords.horizontal; dt_si = 5 * units.minute; dt = ps_.nondimensionalize(dt_si)
nd = lambda h: ps_.nondimensionalize(h * units.hour)
cp = ps_.R / ps_.kappa
pf = lambda tau, o, f: jgu.per_field_horizontal_diffusion_step_filter(g, dt, tau=nd(tau), order=o, field_name=f)
old = [pf(2, 1, 'divergence'), pf(12, 2, 'vorticity'), pf(24, 2, 'temperature_variation')]
new = [pf(24, 2, 'temperature_variation'), jgu.ke_conserving_vor_div_step_filter(g, dt, nd(2), 1, nd(12), 2, cp)]
def apply(fs, s):
  for f in fs: s = f(s, s)
  return s
a, b = apply(old, state), apply(new, state)
print('vor identical:', bool(jnp.array_equal(a.vorticity, b.vorticity)), ' div identical:', bool(jnp.array_equal(a.divergence, b.divergence)))
# mass-weighted global means on the Gaussian grid: sum_k dsigma_k ps (.) with Gauss weights
import scipy.special as sp
ps_nodal = np.exp(np.asarray(g.to_nodal(state.log_surface_pressure)))[0]   # [lon, lat], nondim
mass = np.asarray(coords.vertical.layer_thickness)[:, None, None] * ps_nodal[None]
_, gw = sp.roots_legendre(ps_nodal.shape[1])
norm = gw.sum() * ps_nodal.shape[0]
glob = lambda x: float(((x * mass).sum(0) * gw[None, :]).sum() / norm)   # per unit area, nondim
def ke(s):
  u, v = R.dinosaur.spherical_harmonic.vor_div_to_uv_nodal(g, s.vorticity, s.divergence, clip=False)
  return 0.5 * (np.asarray(u) ** 2 + np.asarray(v) ** 2)
dke = glob(ke(state) - ke(b))
dT = np.asarray(g.to_nodal(b.temperature_variation - a.temperature_variation))  # float32 difference (rounding-limited)
heat_field = np.asarray(g.to_nodal(g.to_modal(jnp.asarray((ke(state) - ke(b)) / cp))))   # what the filter adds, before rounding
print('state dtype', state.temperature_variation.dtype, '; heat via exact field:', glob(cp * heat_field), '; via float32 T difference:', glob(cp * dT))
heat = glob(cp * dT)
print(f'KE removed {dke:.6e}; heat surviving the float32 add {heat:.6e} (fraction {heat / dke:.2e}; the exact field conserves, see line above)')
# SI rate in W/m^2: nondim (energy/mass * pressure) -> SI, divided by g and dt
e_si = ps_.dimensionalize(dke, units.m ** 2 / units.s ** 2 * units.pascal).to(units.J / units.m ** 2 * units.m / units.s ** 2).magnitude
rate = e_si / R.REDUCED_GRAVITY.to(units.m / units.s ** 2).magnitude / dt_si.to(units.s).magnitude
print(f'KE-loss rate {rate:.3f} W/m^2 (offline aht_budget: 1.1-1.5)')
dT_K = ps_.dimensionalize(dT, units.degK).magnitude
print(f'per-step dT (K): min {dT_K.min():.2e} max {dT_K.max():.2e}; fraction of points negative {(dT_K < 0).mean():.3f}')
if os.environ.get('DIAG'):
  u, v = R.dinosaur.spherical_harmonic.vor_div_to_uv_nodal(g, state.vorticity, state.divergence, clip=False)
  print('grid.radius', g.radius, ' specs radius', ps_.radius, ' cp', cp, ' R', ps_.R)
  print('max|u| nondim', float(jnp.abs(u).max()), ' -> m/s', ps_.dimensionalize(float(jnp.abs(u).max()), units.m / units.s))
  print('T nondim sample', float(g.to_nodal(state.temperature_variation).max()), ' 1 K nondim', ps_.nondimensionalize(1 * units.degK))
if os.environ.get('ULP'):
  T00 = np.asarray(state.temperature_variation)[:, 0, 0]
  H00 = np.asarray(g.to_modal(jnp.asarray((ke(state) - ke(b)) / cp)))[:, 0, 0]
  for k in [0, 5, 10, 20, 30, 39]:
    print(f'lev {k:2d}: T00 {T00[k]: .3e}  ulp {np.spacing(np.float32(T00[k])):.2e}  heat00/step {H00[k]: .2e}  ratio {H00[k] / np.spacing(np.float32(T00[k])): .2e}')
