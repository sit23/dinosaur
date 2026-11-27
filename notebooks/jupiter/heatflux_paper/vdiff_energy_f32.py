"""T5 deep-warming check: is the full vertical-diffusion filter (heat + momentum + dissipative heating, t00 carrier path)
an energy SOURCE in float32? One step on the T4/T5 end states: mass-weighted global-mean dT per step from the filter,
float32 carrier path (as run) vs float64 direct path, converted to W/m2; and the KE removed (= what dissipative heating returns).
Run twice: JAX_ENABLE_X64=1 (writes the float64 reference) then without."""
import sys, os, numpy as np, jax, jax.numpy as jnp
sys.argv = ['x', 'main', '6000', '10', '--core', 'hybrid', '--ic', 'gm', '--t00_offset', '--keheat', '--keheat_uniform']
import run_t85_smallJ_validated as R
import dinosaur, jupiter_gcm_utils as jgu
SH = dinosaur.spherical_harmonic; VD = dinosaur.vertical_diffusion; units = R.units
coords = dinosaur.coordinate_systems.CoordinateSystem(horizontal=SH.Grid.construct(max_wavenumber=85, gaussian_nodes=64), vertical=jgu.SB81SigmaCoordinates(R.isca_matched_boundaries(40, 4.5)))
ps_ = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(radius_si=R.REDUCED_RADIUS, angular_velocity_si=R.REDUCED_OMEGA, gravity_acceleration_si=R.REDUCED_GRAVITY, scale=R.REDUCED_SCALE,
    ideal_gas_constant_si=3750.0 * units.J / units.kg / units.degK, kappa_si=0.3034 * units.dimensionless)
_, ref_temps, _ = jgu.initial_state(coords, ps_, p0=R.P0)
TK = float(ps_.dimensionalize(1.0, units.degK).magnitude)           # K per nondim T
VS = float(ps_.dimensionalize(1.0, units.m / units.s).magnitude)    # m/s per nondim velocity
D = '/disca/share/sit204/dinosaur_runs/'
CKS = {'T4': D + 'smallJ_t85_validated_keheatU_t00off_sb81_gmIC_del_flux_0_T4/smallJ_t85_validated_keheatU_t00off_sb81_gmIC_del_flux_0_T4_checkpoint.npz',
       'T5': D + 'smallJ_t85_validated_vdiffD_keheatU_t00off_sb81_gmIC_del_flux_0_T5/smallJ_t85_validated_vdiffD_keheatU_t00off_sb81_gmIC_del_flux_0_T5_checkpoint.npz'}
DT = 600.0; P0 = 3e5; G = 7.77; CP = 3750.0 / 0.3034
f = VD.make_step_filter(coords, ps_, ref_temps, dt_si=10 * units.minute, rich_prandtl=1.0, diffuse_heat=True, dissipative_heating=True, isca_heights=True)
dsig = np.asarray(coords.vertical.layer_thickness, np.float64)
def gm(x):  # global mean of a nodal [lev, lon, lat] field -> [lev], float64
    return np.asarray(coords.horizontal.integrate(jnp.asarray(x)), np.float64) / (4 * np.pi)
def diag(s0, s1):
    """mass-weighted (ps*dsig) global-mean T change [K] and KE change [J/kg], float64 numpy on nodal fields."""
    out = []
    for s in (s0, s1):
        T = np.asarray(coords.horizontal.to_nodal(s.temperature_variation), np.float64)
        u, v = SH.vor_div_to_uv_nodal(coords.horizontal, s.vorticity, s.divergence, clip=False)
        ps = np.exp(np.asarray(coords.horizontal.to_nodal(s.log_surface_pressure), np.float64))
        w = ps * dsig[:, None, None]
        out.append(((T * w).sum(0), ((0.5 * (np.asarray(u, np.float64) ** 2 + np.asarray(v, np.float64) ** 2)) * w).sum(0), w.sum(0)))
    W = gm(out[0][2][None])[0]
    dT = gm((out[1][0] - out[0][0])[None])[0] / W * TK
    dK = gm((out[1][1] - out[0][1])[None])[0] / W * VS ** 2
    return dT, dK
x64 = os.environ.get('JAX_ENABLE_X64') == '1'
tmp = os.environ.get('CLAUDE_JOB_DIR', '/tmp') + '/tmp/'
for name, ck in CKS.items():
    st32, _ = jgu.load_checkpoint(ck)
    t00 = np.asarray(st32.temperature_variation)[:, 0, 0]
    if x64:
        st = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), st32)
        out = f(st, st); dT, dK = diag(st, out); np.save(tmp + f've_{name}.npy', [dT, dK])
        lab = 'float64 direct'
    else:
        t32 = t00.astype(np.float32); car = jgu.shift_t00(st32, t32, -1)
        car = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float32), car)
        o = f.with_t00(t32)(car, car)
        # energy on the carrier (constant per-level offset cancels in the difference)
        dT, dK = diag(jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), car), jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), o))
        lab = 'float32 carrier'
    Wm2 = lambda dT: CP * P0 / G * dT / DT
    print(f'{name} {lab}: mass-mean dT/step {dT:+.3e} K ({Wm2(dT):+.3f} W/m2); KE change {dK:+.3e} J/kg ({P0/G*dK/DT:+.3f} W/m2); '
          f'total {Wm2(dT) + P0/G*dK/DT:+.4f} W/m2', flush=True)
