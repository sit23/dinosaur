"""Spectrally interpolate (zero-pad) a T85 checkpoint to T170 and check conservation (CPU).
python heatflux_paper/interp_t85_to_t170.py SRC_CKPT DST_CKPT
Checks: global-mean T (area- and mass-weighted), global-mean ps / total mass, KE, and spectral energy beyond n = 85."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); JUP = os.path.dirname(HERE)
sys.path.insert(0, JUP); sys.path.insert(0, os.path.dirname(os.path.dirname(JUP)))
import numpy as np, jax.numpy as jnp, dinosaur
from dinosaur import coordinate_systems as cs, spherical_harmonic as sh
import jupiter_gcm_utils as jgu
units = dinosaur.scales.units
R0 = 25559e3 * units.m; OM = 1.0124e-4 / units.s
ps_ = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(radius_si=R0, angular_velocity_si=OM,
    gravity_acceleration_si=7.77 * units.m / units.s**2, scale=dinosaur.scales.Scale(R0, 1 / (2 * OM), 1 * units.kilogram, 1 * units.degK),
    ideal_gas_constant_si=3750.0 * units.J / units.kg / units.degK, kappa_si=0.3034 * units.dimensionless)
def bnds(n, h):
  b = np.zeros(n + 1); b[n] = 1.0
  for i in range(1, n): b[i] = np.exp(-h * (n - i) / n)
  return b
vert = dinosaur.sigma_coordinates.SigmaCoordinates(bnds(40, 4.5))
c85 = cs.CoordinateSystem(horizontal=sh.Grid.construct(max_wavenumber=85, gaussian_nodes=64), vertical=vert)
c170 = cs.CoordinateSystem(horizontal=sh.Grid.construct(max_wavenumber=170, gaussian_nodes=128), vertical=vert)
_, rt, _ = jgu.initial_state(c85, ps_, p0=3e5 * units.pascal)
st, meta = jgu.load_checkpoint(sys.argv[1])
st170 = cs.get_spectral_interpolate_fn(c85, c170)(st)
Tk = float(ps_.dimensionalize(1.0, units.degK).magnitude); vel = float(ps_.dimensionalize(1.0, units.m / units.s).magnitude)
def diag(c, s):
  g = c.horizontal; _, sl = g.nodal_mesh; w = np.asarray(g.nodal_axes[1] * 0 + 1) if False else None
  T = (np.asarray(g.to_nodal(s.temperature_variation)) + np.asarray(rt)[:, None, None]) * Tk
  ps = np.exp(np.asarray(g.to_nodal(s.log_surface_pressure))[0])
  lat = np.arcsin(sl); wq = np.cos(lat) if False else None
  wts = np.asarray(sh.Grid.construct(max_wavenumber=g.total_wavenumbers - 1, gaussian_nodes=g.latitude_nodes // 2).nodal_mesh[1]) * 0  # placeholder
  qw = np.polynomial.legendre.leggauss(g.latitude_nodes)[1][None, :] * np.ones_like(ps)  # Gaussian weights (lon, lat)
  dsig = np.diff(np.asarray(vert.boundaries))
  u, v = (np.asarray(x) * vel for x in sh.vor_div_to_uv_nodal(g, s.vorticity, s.divergence))
  am = lambda x: float((x * qw).sum() / qw.sum())
  Tmass = float((T * dsig[:, None, None] * ps[None] * qw[None]).sum() / (dsig[:, None, None] * ps[None] * qw[None]).sum())
  ke = float((0.5 * (u**2 + v**2) * dsig[:, None, None] * ps[None] * qw[None]).sum() / (dsig[:, None, None] * ps[None] * qw[None]).sum())
  return dict(T_area=am(T.mean(0)), T_mass=Tmass, ps_mean=am(ps), KE=ke)
d85, d170 = diag(c85, st), diag(c170, st170)
for k in d85: print(f'{k:8s} T85 {d85[k]:.6g}  T170 {d170[k]:.6g}  rel diff {(d170[k] - d85[k]) / d85[k]:+.2e}')
# spectral power beyond n = 85 in the T170 state (total wavenumber index on the last axis)
for name in ('vorticity', 'divergence', 'temperature_variation'):
  x = np.asarray(getattr(st170, name)); tot = (x**2).sum(); hi = (x[..., 86:]**2).sum() + (x[:, 172:, :]**2).sum() if x.shape[1] > 172 else (x[..., 86:]**2).sum()
  print(f'{name:22s} fraction of spectral power at n > 85 or m > 85: {hi / tot:.2e}')
np.savez  # noqa
jgu.save_checkpoint(sys.argv[2], st170, {**{k: v for k, v in meta.items()}, 'chunks_completed': 0, 'interpolated_from': sys.argv[1]})
print('wrote', sys.argv[2], 'shape', np.asarray(st170.vorticity).shape)
