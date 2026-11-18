"""Linear growth of the truncation-edge band (n >= NLO) under the DYNAMICS ONLY (PrimitiveEquations explicit + implicit).
Perturbation x_e = the checkpoint's own n >= NLO band (eps-scaled); background = rest (winds zero, same T, ps) or the flow without the band.
Rate per field = <x_e, L x_e>_band / <x_e, x_e>_band (1/day), L x = [F(bg + eps x) - F(bg)] / eps; band = n >= NLO.
Positive = the dynamics amplify the edge pattern. Also the same with the band's parity scrambled (random signs per mode) as a control.
python edge_linear.py CHECKPOINT DEL_FLUX [NLO]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); JUP = os.path.dirname(HERE)
sys.path.insert(0, JUP); sys.path.insert(0, os.path.dirname(os.path.dirname(JUP))); os.chdir(JUP)
import numpy as np
ck, dflux = sys.argv[1], float(sys.argv[2]); NLO = int(sys.argv[3]) if len(sys.argv) > 3 else 81
sys.argv = ['run_t85_smallJ_validated.py', 'spinup', '10', '5']
exec(open('run_t85_smallJ_validated.py').read().replace("if __name__ == '__main__':\n  main()", ''))
import jax, jax.numpy as jnp
coords = dinosaur.coordinate_systems.CoordinateSystem(
    horizontal=dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=85, gaussian_nodes=64),
    vertical=dinosaur.sigma_coordinates.SigmaCoordinates(isca_matched_boundaries(40, 4.5)))
ps_ = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
    radius_si=REDUCED_RADIUS, angular_velocity_si=REDUCED_OMEGA, gravity_acceleration_si=REDUCED_GRAVITY,
    scale=REDUCED_SCALE, ideal_gas_constant_si=3750.0 * units.J / units.kg / units.degK, kappa_si=0.3034 * units.dimensionless)
_, ref_temps, orography = jgu.initial_state(coords, ps_, p0=P0)
X, _ = jgu.load_checkpoint(ck)
flux = dinosaur.grey_radiation.legendre_p2_internal_flux(FLUX0 * units.W / units.m**2, dflux * units.W / units.m**2)
dyn = list(jgu.build_model_equations('grey_radiation', coords, ps_, ref_temps, orography, P0,
                                     drag_kwargs=DRAG_KWARGS, forcing_kwargs={'flux_heat_gp': flux}))[0]
print('dynamics:', type(dyn).__name__, type(dyn).__module__)
F = lambda s: jax.tree_util.tree_map(lambda a, b: a + b, dyn.explicit_terms(s), dyn.implicit_terms(s))
_, n = coords.horizontal.modal_axes; B = jnp.asarray(n >= NLO); day = float(ps_.nondimensionalize(1 * units.day))
FIELDS = ('vorticity', 'divergence', 'temperature_variation')
def band(s, keep):  # keep the band (keep=True) or remove it
  m = B if keep else ~B
  return dataclasses.replace(s, **{f: getattr(s, f) * m for f in FIELDS})
def rates(bg, xe, eps=1e-3, label=''):
  pert = dataclasses.replace(bg, **{f: getattr(bg, f) + eps * getattr(xe, f) for f in FIELDS})
  d0, d1 = F(bg), F(pert)
  out = []
  for f in FIELDS:
    Lx = (np.asarray(getattr(d1, f)) - np.asarray(getattr(d0, f))) / eps; x = np.asarray(getattr(xe, f))
    m = np.broadcast_to(np.asarray(B), x.shape); num = (x * Lx)[m].sum(); den = (x * x)[m].sum()
    out.append(num / den * day if den > 0 else np.nan)
  print(f'{label:45s} rate (1/day) zeta {out[0]:+9.3f}   delta {out[1]:+9.3f}   T {out[2]:+9.3f}')
xe = band(X, True); bgflow = band(X, False)
rest = dataclasses.replace(X, vorticity=X.vorticity * 0, divergence=X.divergence * 0)
rng = np.random.default_rng(0)
xs = dataclasses.replace(xe, **{f: getattr(xe, f) * rng.choice([-1.0, 1.0], size=getattr(xe, f).shape) for f in FIELDS})
rates(rest, xe, label='about rest (same T, ps), own edge pattern')
rates(bgflow, xe, label='about the flow (band removed), own edge pattern')
rates(bgflow, xs, label='about the flow, edge band with random signs')
for e in (1e-2, 1e-4):
  rates(bgflow, xe, eps=e, label=f'about the flow, own pattern, eps {e:g}')
