"""Integrate the DYNAMICS ONLY (upstream PrimitiveEquations + imex_rk_sil3, no filter, no physics) from a resting state
plus eps x (the checkpoint's own n >= 81 band), and track the band energy. Exponential growth = a linear edge instability.
BG=uniform: T = reference profile, ps uniform (pure upstream setup). BG=sameT: keep the checkpoint's T and ps.
python edge_integrate.py CHECKPOINT DAYS [DT_MIN]"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); JUP = os.path.dirname(HERE)
sys.path.insert(0, JUP); sys.path.insert(0, os.path.dirname(os.path.dirname(JUP))); os.chdir(JUP)
import numpy as np
ck, days = sys.argv[1], float(sys.argv[2]); dtm = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
sys.argv = ['run_t85_smallJ_validated.py', 'spinup', '10', '5']
exec(open('run_t85_smallJ_validated.py').read().replace("if __name__ == '__main__':\n  main()", ''))
import jax, jax.numpy as jnp
coords = dinosaur.coordinate_systems.CoordinateSystem(
    horizontal=dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=85, gaussian_nodes=64),
    vertical=dinosaur.sigma_coordinates.SigmaCoordinates(isca_matched_boundaries(40, 4.5)))
ps_ = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
    radius_si=REDUCED_RADIUS, angular_velocity_si=REDUCED_OMEGA, gravity_acceleration_si=REDUCED_GRAVITY,
    scale=REDUCED_SCALE, ideal_gas_constant_si=3750.0 * units.J / units.kg / units.degK, kappa_si=0.3034 * units.dimensionless)
st0, ref_temps, orography = jgu.initial_state(coords, ps_, p0=P0)
X, _ = jgu.load_checkpoint(ck)
dyn = dinosaur.primitive_equations.PrimitiveEquations(ref_temps, orography, coords, ps_)
_, n = coords.horizontal.modal_axes; B = jnp.asarray(n >= 81); eps = 1e-3
FIELDS = ('vorticity', 'divergence', 'temperature_variation')
if os.environ.get('BG', 'uniform') == 'uniform':
  lsp = X.log_surface_pressure * 0; lsp = lsp.at[..., 0, 0].set(X.log_surface_pressure[..., 0, 0])
  bg = dataclasses.replace(X, vorticity=X.vorticity * 0, divergence=X.divergence * 0, temperature_variation=X.temperature_variation * 0, log_surface_pressure=lsp)
else:
  bg = dataclasses.replace(X, vorticity=X.vorticity * 0, divergence=X.divergence * 0)
s = dataclasses.replace(bg, **{f: getattr(bg, f) + eps * getattr(X, f) * B for f in FIELDS}, sim_time=0.0)
dt = float(ps_.nondimensionalize(dtm * units.minute)); nday = int(round(1440 / dtm))
step = jax.jit(dinosaur.time_integration.imex_rk_sil3(dyn, dt))
_, ll = coords.horizontal.modal_axes; w = np.where(ll > 0, 1.0 / np.maximum(ll * (ll + 1), 1), 0)
def diag(s):
  z, d = np.asarray(s.vorticity), np.asarray(s.divergence); bm = np.asarray(B)
  ke_b = ((z ** 2 + d ** 2) * w)[..., bm].sum(); ke_o = ((z ** 2 + d ** 2) * w)[..., ~bm].sum()
  return ke_b, ke_o, (z[..., bm] ** 2).sum(), (d[..., bm] ** 2).sum()
k0 = diag(s); print(f'BG={os.environ.get("BG", "uniform")} dt={dtm} min; day 0: band KE 1, outside-band KE {k0[1]/k0[0]:.2e}')
t0 = time.time(); every = max(1, nday // 4)
for i in range(1, int(days * nday) + 1):
  s = step(s)
  if i % every == 0:
    k = diag(s)
    print(f'day {i/nday:5.2f}: band KE {k[0]/k0[0]:9.3e}  outside {k[1]/k0[0]:9.3e}  band zeta^2 {k[2]/k0[2]:9.3e}  band delta^2 {k[3]/k0[3]:9.3e}  ({time.time()-t0:.0f}s)', flush=True)
