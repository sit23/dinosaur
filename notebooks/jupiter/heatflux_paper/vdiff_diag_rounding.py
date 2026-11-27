"""Round-4 REVISE 2: test the diag-rounding mechanism. In float32, diag = 1 - sup - sub (sup, sub <= 0) rounds
(to 1 where |sup|+|sub| < 2^-24), so a row of A no longer sums to 1 and A^-1 does not preserve constants: the full-s
solve gives dT_k ~ e_k s_k, with e_k = (1 + |sup| + |sub|)_exact - fl32(diag). Predicts the leak from the T4/T5 states
alone (no solve), to compare with the old code's measured one-step leak (vdiff_energy_f32.py on f55dc19)."""
import sys, numpy as np, jax, jax.numpy as jnp, jax.experimental
sys.argv = ['x', 'main', '6000', '10', '--core', 'hybrid', '--ic', 'gm', '--t00_offset', '--keheat', '--keheat_uniform']
import run_t85_smallJ_validated as R
import dinosaur, jupiter_gcm_utils as jgu
SH = dinosaur.spherical_harmonic; VD = dinosaur.vertical_diffusion; units = R.units
coords = dinosaur.coordinate_systems.CoordinateSystem(horizontal=SH.Grid.construct(max_wavenumber=85, gaussian_nodes=64), vertical=jgu.SB81SigmaCoordinates(R.isca_matched_boundaries(40, 4.5)))
P = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(radius_si=R.REDUCED_RADIUS, angular_velocity_si=R.REDUCED_OMEGA, gravity_acceleration_si=R.REDUCED_GRAVITY, scale=R.REDUCED_SCALE,
    ideal_gas_constant_si=3750.0 * units.J / units.kg / units.degK, kappa_si=0.3034 * units.dimensionless)
_, ref_temps, _ = jgu.initial_state(coords, P, p0=R.P0)
TK = float(P.dimensionalize(1.0, units.degK).magnitude)
dt = P.nondimensionalize(10 * units.minute); tau = P.nondimensionalize(21600 * units.s); small = P.nondimensionalize(VD._SMALL * units.m**2 / units.s**2)
D = '/disca/share/sit204/dinosaur_runs/'
CKS = {'T4': D + 'smallJ_t85_validated_keheatU_t00off_sb81_gmIC_del_flux_0_T4/smallJ_t85_validated_keheatU_t00off_sb81_gmIC_del_flux_0_T4_checkpoint.npz',
       'T5': D + 'smallJ_t85_validated_vdiffD_keheatU_t00off_sb81_gmIC_del_flux_0_T5/smallJ_t85_validated_vdiffD_keheatU_t00off_sb81_gmIC_del_flux_0_T5_checkpoint.npz'}
b = np.asarray(coords.vertical.boundaries)[:, None, None]; dsig = np.diff(b[:, 0, 0])
CP, P0, G = 3750.0 / 0.3034, 3e5, 7.77
for name, ck in CKS.items():
    st, _ = jgu.load_checkpoint(ck)
    T = jnp.asarray(ref_temps)[:, None, None] + coords.horizontal.to_nodal(st.temperature_variation)
    T = jnp.asarray(T, jnp.float32)
    ph = jnp.asarray(b * jnp.exp(coords.horizontal.to_nodal(st.log_surface_pressure)), jnp.float32)
    u, v = SH.vor_div_to_uv_nodal(coords.horizontal, st.vorticity, st.divergence, clip=False)
    z = VD.isca_full_level_height(T, ph, P.R, P.g)
    k = VD.young_read_diffusivity(T, u, v, z, P.g, P.Cp, tau=tau, small=small)
    sub, diag, sup = VD._implicit_coefficients(k, T, z, ph, P.R, P.g, dt)
    sub = jnp.asarray(sub, jnp.float32); sup = jnp.asarray(sup, jnp.float32)
    diag = jnp.float32(1.0) - sup - sub            # float32 as in the run (old code: 1.0 - sup - sub)
    assert diag.dtype == jnp.float32
    exact = 1.0 - np.asarray(sup, np.float64) - np.asarray(sub, np.float64)
    e = exact - np.asarray(diag, np.float64)                      # row-sum defect of A
    s = np.asarray(T, np.float64) + P.g / P.Cp * np.asarray(z, np.float64)
    w = np.cos(np.arcsin(np.asarray(coords.horizontal.nodal_mesh[1])))  # not needed: use integrate
    pred = np.asarray(coords.horizontal.integrate(jnp.asarray((e * s * dsig[:, None, None]).sum(0)))) / (4 * np.pi) * TK
    frac = float((np.abs(np.asarray(sup)) + np.abs(np.asarray(sub)) < 2.0**-24).mean())
    print(f'{name}: predicted mass-mean dT/step from diag rounding {pred:+.3e} K = {CP*P0/G*pred/600:+.3f} W/m2; '
          f'points with |sup|+|sub| < 2^-24: {100*frac:.1f} %; mean e {e.mean():+.2e}', flush=True)
    # Split: (a) float32 coefficients+s solved in float64 vs (b) the float32 solve (old code), each minus the exact float64 solve
    def gmean(dT):
        return float(np.asarray(coords.horizontal.integrate(jnp.asarray((np.asarray(dT, np.float64) * dsig[:, None, None]).sum(0)))) / (4 * np.pi) * TK * CP * P0 / G / 600)
    s32 = jnp.asarray(s, jnp.float32)
    if True:
        f64 = lambda a: np.asarray(a, np.float64)
        sup64, sub64 = f64(sup), f64(sub)
        J = lambda a: jnp.asarray(a, jnp.float64)
        x_exact = np.asarray(VD._thomas_solve(J(sub64), J(1.0 - sup64 - sub64), J(sup64), J(f64(s32))))   # exact row sums
        x_coef = np.asarray(VD._thomas_solve(J(sub64), J(f64(diag)), J(sup64), J(f64(s32))))              # f32-rounded diag, f64 arithmetic
    x32 = np.asarray(VD._thomas_solve(sub, diag, sup, s32), np.float64)                         # old code
    print(f'{name}: leak vs exact solve: f32 diag only {gmean(x_coef - x_exact):+.3f} W/m2; full f32 solve {gmean(x32 - x_exact):+.3f} W/m2; '
          f'f32 solve minus f32-diag-f64-solve {gmean(x32 - x_coef):+.3f}', flush=True)
