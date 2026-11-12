"""Temperature (and wind) tendencies BY TERM for the Isca-IC start of the
validated config (drag everywhere + sponge + Isca kappa), at t = 0 (the IC)
and at saved snapshots of the diagnostic run (diagA: dt 5 min, 0.5-d output).
Why does the polar top collapse to negative T within 3 days?

Terms: dynamics explicit + implicit (PrimitiveEquations), radiation,
convection, near-surface drag, sponge; and the per-field T filter as a rate
(filter(x) - x)/dt for dt = 5 min.

python heatflux_paper/tendency_by_term.py [SNAPSHOT_TIMES...]
"""

import dataclasses
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
JUP = os.path.dirname(HERE)
sys.path.insert(0, JUP)
sys.path.insert(0, os.path.dirname(os.path.dirname(JUP)))
os.chdir(JUP)

import numpy as np
import xarray as xr

times = [float(x) for x in sys.argv[1:]] or [0.5, 1.0, 2.0]
sys.argv = ['run_t85_smallJ_validated.py', 'spinup', '10', '5']
src = open('run_t85_smallJ_validated.py').read().replace("if __name__ == '__main__':\n  main()", '')
exec(src)  # defines coords-building helpers, IscaRayleighSponge, isca_ic, constants

coords = dinosaur.coordinate_systems.CoordinateSystem(
    horizontal=dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=85, gaussian_nodes=64),
    vertical=dinosaur.sigma_coordinates.SigmaCoordinates(isca_matched_boundaries(40, 4.5)))
ps_ = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
    radius_si=REDUCED_RADIUS, angular_velocity_si=REDUCED_OMEGA,
    gravity_acceleration_si=REDUCED_GRAVITY, scale=REDUCED_SCALE,
    ideal_gas_constant_si=3750.0 * units.J / units.kg / units.degK,
    kappa_si=0.3034 * units.dimensionless)
state0, ref_temps, orography = jgu.initial_state(coords, ps_, p0=P0)
state0 = isca_ic(state0, coords, ps_, ref_temps)
flux = dinosaur.grey_radiation.legendre_p2_internal_flux(FLUX0 * units.W / units.m**2, 0.0 * units.W / units.m**2)
eqs = list(jgu.build_model_equations('grey_radiation', coords, ps_, ref_temps, orography, P0,
                                     drag_kwargs=DRAG_KWARGS, forcing_kwargs={'flux_heat_gp': flux}))
eqs.append(IscaRayleighSponge(coords, ps_, P0.to(units.pascal).magnitude))
names = ['dynamics', 'radiation', 'convection', 'drag', 'sponge']
dt_nd = ps_.nondimensionalize(5 * units.minute)
ev = coords.horizontal.laplacian_eigenvalues
tfilt = np.exp(-dt_nd / (ps_.nondimensionalize(24 * units.hour) * abs(ev[-1]) ** 2) * (-ev) ** 2)

K_PER_DAY = float(ps_.dimensionalize(1.0, units.degK).magnitude) / float(ps_.dimensionalize(1.0, units.day).magnitude)
_, sin_lat = coords.horizontal.nodal_mesh
lat = np.rad2deg(np.arcsin(sin_lat[0]))
b = np.asarray(coords.vertical.boundaries); sig = 0.5 * (b[1:] + b[:-1])
TOP = sig < float(os.environ.get('TOPSIG', '0.04'))
POLE = np.abs(lat) > float(os.environ.get('POLELAT', '70'))
nodal = lambda x: np.asarray(coords.horizontal.to_nodal(x))


def report(state, label):
  T = nodal(state.temperature_variation) + np.asarray(ref_temps)[:, None, None]
  Tk = T * float(ps_.dimensionalize(1.0, units.degK).magnitude)
  reg = np.ix_(TOP, np.arange(T.shape[1]), POLE)
  print(f'\n{label}: polar-top region (sigma < 0.04, |lat| > 70): T {Tk[reg].min():.1f}-{Tk[reg].max():.1f} K '
        f'(min at sigma {sig[np.unravel_index(Tk[reg].argmin(), Tk[reg].shape)[0]]:.4f})')
  tot = 0.0
  rows = []
  for n, e in zip(names, eqs):
    ex = e.explicit_terms(state)
    dT = nodal(ex.temperature_variation)
    if n == 'dynamics':
      im = e.implicit_terms(state)
      dT_im = nodal(im.temperature_variation)
      rows.append(('dynamics explicit', dT)); rows.append(('dynamics implicit', dT_im))
      tot = tot + dT + dT_im
    else:
      rows.append((n, dT)); tot = tot + dT
  rows.append(('T filter (rate)', nodal((tfilt - 1) * state.temperature_variation) / dt_nd))
  tot = tot + rows[-1][1]
  rows.append(('TOTAL', tot))
  for n, dT in rows:
    r = dT[reg] * K_PER_DAY
    print(f'  {n:18s} K/day: mean {r.mean():+9.2f}  min {r.min():+9.2f}  max {r.max():+9.2f}')
  return Tk


report(state0, 't = 0 (Isca IC at rest)')
fs = sorted(glob.glob('runs/' + os.environ.get('DIAGRUN', 'smallJ_t85_validated_del_flux_0_diagA_spinup') + '/*_chunk_*.nc'))
ds = xr.open_mfdataset(fs, combine='by_coords')
for t in times:
  s = ds.sel(time=t, method='nearest')
  g = lambda k: coords.horizontal.to_modal(s[k].transpose('level', 'lon', 'lat').values.astype(np.float32))
  tu = float(ps_.dimensionalize(1.0, units.s).magnitude)  # saved vor/div are SI (1/s); model wants nondim
  st = dinosaur.primitive_equations.State(
      vorticity=g('vorticity') * tu, divergence=g('divergence') * tu,
      temperature_variation=g('temperature_variation'),
      log_surface_pressure=coords.horizontal.to_modal(
          s['log_surface_pressure'].transpose('surface', 'lon', 'lat').values.astype(np.float32)),
      sim_time=0.0)
  Tk = report(st, f't = {float(s.time):.1f} d ({os.environ.get("DIAGRUN", "diagA")} snapshot)')
  ok = np.allclose(Tk, s['temperature'].transpose('level', 'lon', 'lat').values, atol=0.5)
  print(f'  (state rebuilt from snapshot; T matches saved temperature: {ok})')
