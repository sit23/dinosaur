"""Float32 deadband test: run N steps of the validated T85 config from a checkpoint and
count, per level, how many steps change temperature_variation[l=0]. Usage: CKPT del_flux [N]"""
import os, sys
ckpt, dfl = sys.argv[1], float(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 100
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.argv = ['x', 'main', '1', '--del_flux', str(dfl)]
import numpy as np, jax, jax.numpy as jnp
import run_t85_smallJ_validated as R
jgu, d, units = R.jgu, R.dinosaur, R.units
coords = d.coordinate_systems.CoordinateSystem(
    horizontal=d.spherical_harmonic.Grid.construct(max_wavenumber=85, gaussian_nodes=64),
    vertical=d.sigma_coordinates.SigmaCoordinates(R.isca_matched_boundaries(40, 4.5)))
ps_ = d.primitive_equations.PrimitiveEquationsSpecs.from_si(
    radius_si=R.REDUCED_RADIUS, angular_velocity_si=R.REDUCED_OMEGA, gravity_acceleration_si=R.REDUCED_GRAVITY,
    scale=R.REDUCED_SCALE, ideal_gas_constant_si=3750.0 * units.J / units.kg / units.degK, kappa_si=0.3034 * units.dimensionless)
_, ref_temps, orography = jgu.initial_state(coords, ps_, p0=R.P0)
state, _ = jgu.load_checkpoint(ckpt)
flux = d.grey_radiation.legendre_p2_internal_flux(R.FLUX0 * units.W / units.m**2, dfl * units.W / units.m**2)
eqs = list(jgu.build_model_equations('grey_radiation', coords, ps_, ref_temps, orography, R.P0,
          drag_kwargs=R.DRAG_KWARGS, forcing_kwargs={'flux_heat_gp': flux}))
eqs.append(R.IscaRayleighSponge(coords, ps_, R.P0.to(units.pascal).magnitude))
dt = ps_.nondimensionalize(5 * units.minute)
nd = lambda h: ps_.nondimensionalize(h * units.hour)
pf = lambda tau, o, f: jgu.per_field_horizontal_diffusion_step_filter(coords.horizontal, dt, tau=nd(tau), order=o, field_name=f)
filters = [jgu.conserve_global_mean_ps_step_filter(), pf(2, 1, 'divergence'), pf(12, 2, 'vorticity'), pf(24, 2, 'temperature_variation')]
step = jax.jit(d.time_integration.step_with_filters(d.time_integration.imex_rk_sil3(d.time_integration.compose_equations(eqs), dt), filters))
if os.environ.get('T00OFF'):
  C = np.asarray(state.temperature_variation)[:, 0, 0].astype(np.float32)
  cstep = jax.jit(d.time_integration.step_with_filters(jgu.imex_rk_sil3_t00_offset(d.time_integration.compose_equations(eqs), dt, C), filters))
  ref1 = step(state); car = jgu.shift_t00(state, C, -1); c1 = jgu.shift_t00(cstep(car), C)
  same = {k: bool(jnp.array_equal(getattr(ref1, k), getattr(c1, k))) for k in ('vorticity', 'divergence', 'log_surface_pressure')}
  tv = jnp.abs(ref1.temperature_variation - c1.temperature_variation).at[:, 0, 0].set(0)
  print('one step vs original: identical', same, '; max |dT| off l=0:', float(tv.max()))
  T = [np.zeros(len(C), np.float64)]
  for i in range(N):
    car = cstep(car); T.append(np.asarray(car.temperature_variation[:, 0, 0], np.float64))
  T = np.array(T) + C[None].astype(np.float64)
  state = jgu.shift_t00(car, C)
else:
  T = [np.asarray(state.temperature_variation[:, 0, 0])]
  for i in range(N):
    state = step(state); T.append(np.asarray(state.temperature_variation[:, 0, 0]))
  T = np.array(T); ch = (np.diff(T, axis=0) != 0).sum(0)
tn = np.asarray(coords.horizontal.to_nodal(state.temperature_variation)).mean((1, 2))
ch = (np.diff(T, axis=0) != 0).sum(0)
print('dtype', T.dtype, '; steps with T00 change per level (of', N, '):'); print(ch)
print('min over levels', ch.min(), 'at level', ch.argmin())
print('nodal-mean T_var per level (K, approx, unweighted):', np.round(ps_.dimensionalize(tn, units.degK).magnitude[[0, 10, 20, 30, 39]], 1))
print('mean |dT00| per step per level / float32 ulp of full T00:', np.round((np.abs(np.diff(T, axis=0)).mean(0) / np.abs(np.spacing(T[0].astype(np.float32))))[[0, 5, 10, 20, 30, 39]], 2))
eq = d.time_integration.compose_equations(eqs)
tend = jax.tree_util.tree_map(lambda a, b: a + b, eq.explicit_terms(state), eq.implicit_terms(state))
dT00 = np.asarray(tend.temperature_variation[:, 0, 0]) * dt          # per-step change, nondim modal
ulp = np.abs(np.spacing(np.asarray(state.temperature_variation[:, 0, 0])))
Y00 = float(np.asarray(coords.horizontal.to_nodal(jnp.zeros_like(state.temperature_variation).at[:, 0, 0].set(1.0)))[0, 0, 0])
cp = 3750.0 / 0.3034; g0 = R.REDUCED_GRAVITY.magnitude; p0 = R.P0.to(units.pascal).magnitude
dp = np.asarray(coords.vertical.layer_thickness) * p0
Wm2 = lambda x: ps_.dimensionalize(x * Y00, units.degK).magnitude / 300.0 * cp * dp / g0   # mean K/step -> W/m^2
print('per level: |tendency|/ulp ->', np.round(np.abs(dT00) / ulp, 3)[::4])
print('deadband threshold (0.5 ulp) in W/m^2 per layer:', np.round(Wm2(0.5 * ulp), 2)[::4], ' column sum', round(float(Wm2(0.5 * ulp).sum()), 1))
print('current net tendency per layer (W/m^2):', np.round(Wm2(dT00), 2)[::4], ' column sum', round(float(Wm2(dT00).sum()), 2))
