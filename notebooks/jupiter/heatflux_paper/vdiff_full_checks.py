"""CPU checks for T5's full vertical diffusion (heat + momentum + dissipative heating, t00-aware):
(1) carrier path (with_t00 on the t00-offset carrier) == direct path on the true state (float64);
(2) total energy  sum[(cp T + KE) dσ ps] conserved by the full filter (heat diffusion of static energy + momentum diffusion + dissipative heat);
(3) float32 carrier path vs float64 reference: T increments agree to float32 roundoff of the INCREMENT, not of T."""
import sys, numpy as np, jax, jax.numpy as jnp
sys.argv = ['x', 'main', '6000', '10', '--core', 'hybrid', '--ic', 'gm', '--t00_offset', '--keheat', '--keheat_uniform']
import run_t85_smallJ_validated as R
import dinosaur, jupiter_gcm_utils as jgu
SH = dinosaur.spherical_harmonic; VD = dinosaur.vertical_diffusion; units = R.units
coords = dinosaur.coordinate_systems.CoordinateSystem(horizontal=SH.Grid.construct(max_wavenumber=85, gaussian_nodes=64), vertical=jgu.SB81SigmaCoordinates(R.isca_matched_boundaries(40, 4.5)))
ps_ = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(radius_si=R.REDUCED_RADIUS, angular_velocity_si=R.REDUCED_OMEGA, gravity_acceleration_si=R.REDUCED_GRAVITY, scale=R.REDUCED_SCALE,
    ideal_gas_constant_si=3750.0 * units.J / units.kg / units.degK, kappa_si=0.3034 * units.dimensionless)
_, ref_temps, _ = jgu.initial_state(coords, ps_, p0=R.P0)
CK = '/disca/share/sit204/dinosaur_runs/smallJ_t85_validated_keheatU_t00off_sb81_gmIC_del_flux_0_T4/smallJ_t85_validated_keheatU_t00off_sb81_gmIC_del_flux_0_T4_checkpoint.npz'
st32, _ = jgu.load_checkpoint(CK)
f = VD.make_step_filter(coords, ps_, ref_temps, dt_si=10 * units.minute, rich_prandtl=1.0, diffuse_heat=True, dissipative_heating=True, isca_heights=True)
def energy(s):
    u, v = SH.vor_div_to_uv_nodal(coords.horizontal, s.vorticity, s.divergence, clip=False)
    T = np.asarray(ref_temps)[:, None, None] + coords.horizontal.to_nodal(s.temperature_variation)
    ps = jnp.exp(coords.horizontal.to_nodal(s.log_surface_pressure)); dsig = jnp.asarray(coords.vertical.layer_thickness)[:, None, None]
    e_t = ps_.Cp * T * ps * dsig; e_k = 0.5 * (u**2 + v**2) * ps * dsig
    return float(coords.horizontal.integrate(e_t.sum(0))), float(coords.horizontal.integrate(e_k.sum(0)))
import os
if os.environ.get('JAX_ENABLE_X64') == '1':
    st = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), st32)
    t00 = np.asarray(st.temperature_variation)[:, 0, 0]
    carrier = jgu.shift_t00(st, t00, -1)
    direct = f(st, st)
    g = f.with_t00(t00); via = jgu.shift_t00(g(carrier, carrier), t00)
    for k in ('vorticity', 'divergence', 'temperature_variation'):
        a, b = np.asarray(getattr(direct, k)), np.asarray(getattr(via, k)); inc = a - np.asarray(getattr(st, k))
        print(f'(1) {k:22s} max|direct - carrier path| {np.abs(a - b).max():.2e}   max|increment| {np.abs(inc).max():.2e}')
    Et0, Ek0 = energy(st); Et1, Ek1 = energy(direct)
    print(f'(2) total energy change {(Et1 + Ek1) - (Et0 + Ek0):.3e} relative to KE removed {Ek1 - Ek0:.3e} (ratio {((Et1+Ek1)-(Et0+Ek0))/abs(Ek1-Ek0):.3f}); without dissipative heating the ratio would be ~ -1')
    ref_inc = np.asarray(direct.temperature_variation) - np.asarray(st.temperature_variation)
    np.save('/home/links/sit204/.claude/jobs/e914301d/tmp/vdiff_ref_inc.npy', ref_inc)
import os
if os.environ.get('JAX_ENABLE_X64') != '1':
    # (3) float32 carrier path
    t00_32 = np.asarray(st32.temperature_variation)[:, 0, 0].astype(np.float32); car32 = jgu.shift_t00(st32, t00_32, -1)
    car32 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), car32)
    g32 = f.with_t00(t00_32); out32 = g32(car32, car32); print('(3) dtype', out32.temperature_variation.dtype); inc32 = np.asarray(out32.temperature_variation) - np.asarray(car32.temperature_variation)
    ref_inc = np.load('/home/links/sit204/.claude/jobs/e914301d/tmp/vdiff_ref_inc.npy'); err = np.abs(inc32 - ref_inc); print(f'(3) float32 carrier-path T-increment error: max {err.max():.2e} vs max increment {np.abs(ref_inc).max():.2e}; l=0 rel err {np.abs(err[:,0,0]).max()/max(np.abs(ref_inc[:,0,0]).max(),1e-30):.2e}')
