"""CPU checks of T1's vertical momentum diffusion (2026-11-21): (1) t00 wrapper equivalence, (2) mixing oracle, (3) K_m vs Isca diff_m.
Run from notebooks/jupiter on CPU."""
import sys, numpy as np, jax, jax.numpy as jnp
sys.argv = ['x', 'main', '6000', '10', '--core', 'hybrid', '--ic', 'gm', '--t00_offset', '--keheat', '--keheat_uniform', '--vdiff', '--vdiff_mode', 'momentum']
import run_t85_smallJ_validated as R
import dinosaur, jupiter_gcm_utils as jgu
SH = dinosaur.spherical_harmonic; VD = dinosaur.vertical_diffusion; units = R.units
coords = dinosaur.coordinate_systems.CoordinateSystem(
    horizontal=SH.Grid.construct(max_wavenumber=85, gaussian_nodes=64), vertical=jgu.SB81SigmaCoordinates(R.isca_matched_boundaries(40, 4.5)))
ps_ = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(radius_si=R.REDUCED_RADIUS, angular_velocity_si=R.REDUCED_OMEGA,
    gravity_acceleration_si=R.REDUCED_GRAVITY, scale=R.REDUCED_SCALE, ideal_gas_constant_si=3750.0 * units.J / units.kg / units.degK, kappa_si=0.3034 * units.dimensionless)
_, ref_temps, _ = jgu.initial_state(coords, ps_, p0=R.P0)
CK = '/disca/share/sit204/dinosaur_runs/smallJ_t85_validated_vdiff_momentum_keheatU_t00off_sb81_gmIC_del_flux_0_T1/smallJ_t85_validated_vdiff_momentum_keheatU_t00off_sb81_gmIC_del_flux_0_T1_checkpoint.npz'
state, _ = jgu.load_checkpoint(CK)
dt = ps_.nondimensionalize(10 * units.minute)
f = VD.make_step_filter(coords, ps_, ref_temps, dt_si=10 * units.minute, rich_prandtl=1.0, diffuse_heat=False)
# (1) wrapper equivalence: direct on the true state vs through the t00 carrier wrapper (same code path as run_integration_chunked)
t00_c = np.asarray(state.temperature_variation)[:, 0, 0].astype(np.float32)
carrier = jgu.shift_t00(state, t00_c, -1)
direct = f(state, state)
full = jgu.shift_t00(carrier, t00_c)
out = f(jgu.shift_t00(carrier, t00_c), full)
wrapped = jax.tree_util.tree_map(lambda c, o, a: c + (o - a), carrier, out, full)
back = jgu.shift_t00(wrapped, t00_c)
for k in ('vorticity', 'divergence', 'temperature_variation', 'log_surface_pressure'):
    a, b = np.asarray(getattr(direct, k)), np.asarray(getattr(back, k)); inc = np.asarray(getattr(direct, k)) - np.asarray(getattr(state, k))
    print(f'(1) {k:22s} max|direct-wrapped| {np.abs(a - b).max():.3e}   max|increment| {np.abs(inc).max():.3e}')
print('(1) momentum-only leaves T bit-identical through the wrapper:', bool(np.array_equal(np.asarray(wrapped.temperature_variation), np.asarray(carrier.temperature_variation))))
# (2) oracle: column momentum conserved (pressure-weighted), column KE reduced
def uv(s): return SH.vor_div_to_uv_nodal(coords.horizontal, s.vorticity, s.divergence, clip=False)
ds_ = np.asarray(coords.vertical.layer_thickness)[:, None, None]
u0, v0 = map(np.asarray, uv(state)); u1, v1 = map(np.asarray, uv(direct))
ps = np.exp(np.asarray(coords.horizontal.to_nodal(state.log_surface_pressure)))
M0, M1 = (u0 * ds_).sum(0), (u1 * ds_).sum(0)
K0, K1 = (0.5 * (u0**2 + v0**2) * ds_).sum(0), (0.5 * (u1**2 + v1**2) * ds_).sum(0)
print(f'(2) column momentum change: max |dM|/max|M| {np.abs(M1 - M0).max() / np.abs(M0).max():.2e};  column KE change: min {(K1-K0).min():.3e} max {(K1-K0).max():.3e} (should be <= 0 up to truncation); frac of columns with KE increase {(K1 - K0 > 1e-12 * K0.max()).mean():.3f}')
# (3) K_m at half levels from the filter's own formula (nondim -> m2/s)
T = np.asarray(ref_temps)[:, None, None] + np.asarray(coords.horizontal.to_nodal(state.temperature_variation))
z = np.asarray(dinosaur.primitive_equations.get_geopotential_on_sigma(jnp.asarray(T), nodal_orography=jnp.zeros_like(jnp.asarray(T[0])), sigma=coords.vertical, gravity_acceleration=ps_.g, ideal_gas_constant=ps_.R)) / ps_.g
km = np.asarray(VD.young_read_diffusivity(jnp.asarray(T), jnp.asarray(u0), jnp.asarray(v0), jnp.asarray(z), ps_.g, ps_.Cp, tau=ps_.nondimensionalize(21600 * units.s), small=ps_.nondimensionalize(1e-4 * units.m**2 / units.s**2)))
to_si = ps_.dimensionalize(1.0, units.m**2 / units.s).to(units.m**2 / units.s).magnitude
km = km * to_si; b = np.asarray(coords.vertical.boundaries)[1:-1]
_, sl = coords.horizontal.nodal_mesh; w = np.cos(np.arcsin(sl[0])); w = w / w.sum()
for p in [0.1, 0.5, 1.0, 2.0]:
    k = int(np.argmin(np.abs(b * 3 - p)))
    print(f'(3) dino K_m at sigma-half {b[k]:.3f} (~{b[k]*3:.2f} bar): global mean {(km[k].mean(0) * w).sum():.3g} m2/s, max {km[k].max():.3g}, frac mixing {(km[k] > 0).mean():.2f}')
