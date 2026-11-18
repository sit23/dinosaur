"""Which term injects the grid-scale noise at del_flux -8? Spectral variance budget at n = 81-85.
From a checkpoint (true state), for each term (dynamics explicit/implicit, radiation, convection, drag, sponge)
and the per-field filters, prints the production of variance in the top band, P = sum_{81<=n<=85} x_n * dx_n/dt,
for vorticity, divergence and T at a few levels. The rate is P / var_hi (1/day): >0 injects, <0 removes.
python heatflux_paper/noise_source.py CHECKPOINT DEL_FLUX [LEVELS]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); JUP = os.path.dirname(HERE)
sys.path.insert(0, JUP); sys.path.insert(0, os.path.dirname(os.path.dirname(JUP))); os.chdir(JUP)
import numpy as np
ck, dflux = sys.argv[1], float(sys.argv[2])
levs = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [0, 5, 20, 30, 35, 39]
sys.argv = ['run_t85_smallJ_validated.py', 'spinup', '10', '5']
exec(open('run_t85_smallJ_validated.py').read().replace("if __name__ == '__main__':\n  main()", ''))
coords = dinosaur.coordinate_systems.CoordinateSystem(
    horizontal=dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=85, gaussian_nodes=int(os.environ.get('GN', 64))),  # GN=86: cubic (alias-reduced) grid
    vertical=dinosaur.sigma_coordinates.SigmaCoordinates(isca_matched_boundaries(40, 4.5)))
ps_ = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
    radius_si=REDUCED_RADIUS, angular_velocity_si=REDUCED_OMEGA, gravity_acceleration_si=REDUCED_GRAVITY,
    scale=REDUCED_SCALE, ideal_gas_constant_si=3750.0 * units.J / units.kg / units.degK, kappa_si=0.3034 * units.dimensionless)
_, ref_temps, orography = jgu.initial_state(coords, ps_, p0=P0)
state, _ = jgu.load_checkpoint(ck)
flux = dinosaur.grey_radiation.legendre_p2_internal_flux(FLUX0 * units.W / units.m**2, dflux * units.W / units.m**2)
eqs = list(jgu.build_model_equations('grey_radiation', coords, ps_, ref_temps, orography, P0,
                                     drag_kwargs=DRAG_KWARGS, forcing_kwargs={'flux_heat_gp': flux}))
eqs.append(IscaRayleighSponge(coords, ps_, P0.to(units.pascal).magnitude))
names = ['dyn explicit', 'radiation', 'convection', 'drag', 'sponge']
print('equations:', [type(e).__name__ for e in eqs])
_, n = coords.horizontal.modal_axes; HI = (n >= 81) & (n <= 85); ALL = n >= 1
ev = coords.horizontal.laplacian_eigenvalues
day = float(ps_.nondimensionalize(1 * units.day))
def filt_rate(tau_h, order):  # (scaling - 1)/dt per mode, dt = 5 min, as in per_field_horizontal_diffusion_step_filter
  dt = float(ps_.nondimensionalize(5 * units.minute)); tau = float(ps_.nondimensionalize(tau_h * units.hour))
  return (np.exp(-dt / (tau * abs(ev[-1]) ** order) * (-ev) ** order) - 1) / dt
frate = {'vorticity': filt_rate(12, 2), 'divergence': filt_rate(2, 1), 'temperature_variation': filt_rate(24, 2)}
tend = {}
for nm, e in zip(names, eqs):
  tend[nm] = e.explicit_terms(state)
tend['dyn implicit'] = eqs[0].implicit_terms(state)
order = ['dyn explicit', 'dyn implicit', 'radiation', 'convection', 'drag', 'sponge']
for f in ('vorticity', 'divergence', 'temperature_variation'):
  x = np.asarray(getattr(state, f))
  print(f'\n{f}: rate = P_hi/var_hi (1/day) by term; frac = var(n81-85)/var(n>=1)')
  print('lev   frac   ' + ' '.join(f'{o:>12s}' for o in order) + '       filter     sum')
  for k in levs:
    xk = x[k]; var = float((xk[:, HI] ** 2).sum())
    rs = []
    for o in order:
      d = np.asarray(getattr(tend[o], f))[k]
      rs.append(float((xk[:, HI] * d[:, HI]).sum()) / var * day)
    fr = float((xk[:, HI] ** 2 * frate[f][None, HI]).sum()) / var * day
    print(f'{k:3d}  {var / float((xk[:, ALL] ** 2).sum()):.3f}  ' + ' '.join(f'{r:12.3g}' for r in rs) + f'  {fr:10.3g}  {sum(rs) + fr:7.3g}')
