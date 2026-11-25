"""Small-Jupiter T85 in the VALIDATED configuration (Stage 1, 2026-11-10):
grey radiation + dry convection + drag EVERYWHERE (zero_eq_drag=False,
kf = 1/10 d, sigma_b = 0.85, energy-conserving) + Isca's upper sponge
(0.5 d above 0.16 bar) + Isca kappa/R (0.3034 / 3750), Isca's 40-level
uneven_sigma grid, 3 bar, per-field diffusion filter.

Two uses:
  1. Fresh Isca-matched validation run (Stephen, 2026-11-11), run exactly
     like Isca's `small_giant_planet_t85_low_diss_consv_energy_drag_full_del_flux_0.0`:
     the same initial condition (Isca's input file col_240_0.0.nc, a
     zonally symmetric T(p, lat) at rest, ps = 3 bar) and the same staging:
       python run_t85_smallJ_validated.py spinup 540 5      # Isca runs 1-3, dt 400 s
       python run_t85_smallJ_validated.py main 27000         # dt 10 min (Isca 1,200 s)
     `main` starts from the spin-up checkpoint and counts its days from the
     START of the run (27000 means 540 d spin-up + 26,460 d main), so the
     comparison window matches Isca's runs 141-150 (days 25,200-27,000).
  2. del_flux sweep (option C): `--del_flux X` gives Isca's Legendre-P2
     internal-flux profile (global mean 5.7 W/m2); `--from CKPT` branches
     from a checkpoint, e.g.
       python run_t85_smallJ_validated.py main 10000 --del_flux -8 --from <ckpt.npz>

Every phase resumes from its own checkpoint.
"""

import argparse
import dataclasses
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import dinosaur
import dinosaur.grey_radiation
import dinosaur.rayleigh_bottom_drag
import dinosaur.vertical_diffusion
import jax
import numpy as np
import xarray as xr
import jupiter_gcm_utils as jgu

units = dinosaur.scales.units
ap = argparse.ArgumentParser()
ap.add_argument('phase', choices=['spinup', 'main'])
ap.add_argument('days', type=int, help='spinup: its length; main: total days since the run start')
ap.add_argument('dt_min', type=float, nargs='?', default=10.0)
ap.add_argument('--del_flux', type=float, default=0.0)
ap.add_argument('--from', dest='from_ckpt', default=None)
ap.add_argument('--tag', default='')
ap.add_argument('--vdiff', action='store_true', help="Isca-matched vertical diffusion (Young-Read, heat + momentum, rich_prandtl=1), as in Isca's drag_full run")
ap.add_argument('--save_days', type=float, default=10.0)
ap.add_argument('--vdiff_dissheat', action='store_true', help='return momentum-diffusion KE loss as local heat (Isca vert_diff do_conserve_energy)')
ap.add_argument('--vdiff_isca_heights', action='store_true', help='full-level heights computed as in Isca (vertical_diffusion isca_heights)')
ap.add_argument('--vdiff_mode', choices=['both', 'heat', 'momentum'], default='both')
ap.add_argument('--ic', choices=['isca', 'gm'], default='isca', help="isca: Isca's zonal-mean T(p,lat) (unstable in dinosaur, see jet_discrepancy.md); gm: its cos-weighted global mean T(p), horizontally uniform")
ap.add_argument('--no_sponge', action='store_true', help='diagnostic only')
ap.add_argument('--trunc', type=int, choices=[42, 85, 170], default=85)
ap.add_argument('--t00_offset', action='store_true', help='store T l=0 relative to its start value (fixes the float32 deadband)')
ap.add_argument('--vor_tau_h', type=float, default=None, help='vorticity filter e-folding time (h) at the truncation; default 12 h (per-field filters only)')
ap.add_argument('--div_order', type=int, default=None, help='divergence high-wavenumber-filter order (1 = del^2 default, 2 = del^4, 4 = del^8)')
ap.add_argument('--div_tau_h', type=float, default=None, help='divergence high-wavenumber-filter e-folding time (h) at the truncation; default 2 h')
ap.add_argument('--temp_order', type=int, default=None, help='temperature high-wavenumber-filter order (default 2 = del^4)')
ap.add_argument('--temp_tau_h', type=float, default=None, help='temperature high-wavenumber-filter e-folding time (h) at the truncation; default 24 h')
ap.add_argument('--vor_order', type=int, default=None, help='vorticity filter order (2 = del^4 default, 4 = del^8)')
ap.add_argument('--edge_n0', type=int, default=None, help='keheat only: extra cutoff damping of vor/div for n > edge_n0 (KE returned as heat)')
ap.add_argument('--edge_tau_h', type=float, default=1.0, help='e-folding time (h) of the edge cutoff at the last retained n')
ap.add_argument('--core', choices=['sigma', 'hybrid'], default='sigma', help='hybrid: upstream Simmons-Burridge core with a = 0 (Isca-like top, alpha_1 = 1); physics on SB81 full levels')
ap.add_argument('--keheat_uniform', action='store_true', help='with --keheat: return the filter KE loss as ONE globally uniform T increment (Isca do_energy_correction style) instead of locally')
ap.add_argument('--keheat', action='store_true', help='per-field filter that returns the vor/div-filter KE loss as local heat')
ap.add_argument('--isca_filter', action='store_true', help="Isca's exponential_cutoff damping (cutoff 60/85, order 4, 7200 s) instead of the per-field filter")
ap.add_argument('--ref_t', choices=['iso288', 'icgm'], default='iso288', help='semi-implicit reference temperature: isothermal 288 K (jgu default, all runs so far) or the global-mean T(p) of the Isca IC')
ap.add_argument('--ckpt_days', type=float, default=30.0)
A = ap.parse_args()

ISCA_IC_FILE = ('/home/links/sit204/Isca/exp/moist_giant_planet/column_version/'
                'mk4/int_flux_sweep/lw_int_flux/input/col_240_0.0.nc')
P0 = 3e5 * units.pascal
FLUX0 = 5.7
SPINUP_DAYS = 540
DRAG_KWARGS = {'kf': 1 / (10 * units.day), 'sigma_b': 0.85, 'zero_eq_drag': False,
               'rc': 0.84, 'do_energy_conserv_ray': True}
SPONGE_PBOTTOM_PA = 16000.0
SPONGE_TIMESCALE = 0.5 * units.day
REDUCED_RADIUS = 25559e3 * units.m
REDUCED_OMEGA = 1.0124e-4 / units.s
REDUCED_GRAVITY = 7.77 * units.m / units.s**2
REDUCED_SCALE = dinosaur.scales.Scale(REDUCED_RADIUS, 1 / (2 * REDUCED_OMEGA), 1 * units.kilogram, 1 * units.degK)

BASE = f'smallJ_t85_validated{("_vdiff" + ("" if A.vdiff_mode == "both" else "_" + A.vdiff_mode) + ("D" if A.vdiff_dissheat else "")) if A.vdiff else ""}{"_refIC" if A.ref_t == "icgm" else ""}{"" if A.trunc == 85 else f"_T{A.trunc}"}{"_iscafilt" if A.isca_filter else ""}{("_keheatU" if A.keheat_uniform else "_keheat") if A.keheat else ""}{"_t00off" if A.t00_offset else ""}{"_sb81" if A.core == "hybrid" else ""}{"_nosponge" if A.no_sponge else ""}{"_gmIC" if A.ic == "gm" else ""}_del_flux_{A.del_flux:g}{A.tag}'
RUNS = os.environ.get('DINO_RUNS_DIR', os.path.join(HERE, 'runs'))  # e.g. /disca/share/sit204/dinosaur_runs for big sweeps
NAME = BASE + ('_spinup' if A.phase == 'spinup' else '')
OUT = os.path.join(RUNS, NAME)
SPINUP_CKPT = os.path.join(RUNS, BASE + '_spinup', BASE + '_spinup_checkpoint.npz')


class IscaRayleighSponge(dinosaur.rayleigh_bottom_drag.RayleighBottomDrag):
  """Isca's damping_driver upper sponge (as in the T85 validation runs)."""

  def __init__(self, coords, physics_specs, p_surface_pa):
    super().__init__(coords, physics_specs, kf=1 / SPONGE_TIMESCALE,
                     zero_eq_drag=False, do_energy_conserv_ray=True)
    b = np.asarray(coords.vertical.boundaries)
    if isinstance(coords.vertical, jgu.SB81SigmaCoordinates):
      p = np.asarray(coords.vertical.centers) * p_surface_pa   # Isca's own (SB81) full levels
    else:  # legacy (validated) log-mean full levels, unchanged for sigma-core runs
      p = np.empty(len(b) - 1)
      p[0] = b[1] / np.e
      p[1:] = (b[2:] - b[1:-1]) / np.log(b[2:] / b[1:-1])
      p = p * p_surface_pa
    profile = np.where(p < SPONGE_PBOTTOM_PA, ((SPONGE_PBOTTOM_PA - p) / SPONGE_PBOTTOM_PA) ** 2, 0.0)
    self.profile = profile[:, np.newaxis, np.newaxis]

  def drag_coeff(self):
    return self.kf * self.profile * np.ones_like(self.lat)


def isca_matched_boundaries(n, h):
  b = np.zeros(n + 1); b[n] = 1.0
  for i in range(1, n):
    b[i] = np.exp(-h * (n - i) / n)
  return b


def isca_ic(state, coords, physics_specs, ref_temps):
  """Isca's own IC: the zonal-mean T(p, lat) of col_240_0.0.nc, at rest (u = v = 0 in the file)."""
  ic = xr.open_dataset(ISCA_IC_FILE, decode_times=False)
  if not np.allclose(ic['phalf'].values / ic['phalf'].values[-1], coords.vertical.boundaries, atol=1e-6):
    raise ValueError('IC vertical grid differs from the Isca-matched boundaries')
  _, sin_lat = coords.horizontal.nodal_mesh
  lat_model = np.rad2deg(np.arcsin(sin_lat[0]))
  t_zm = ic['t'].mean('lon').values  # [pfull, lat]
  if A.ic == 'gm':
    w = np.cos(np.deg2rad(ic.lat.values))
    t_zm = np.broadcast_to(((t_zm * w).sum(1) / w.sum())[:, None], t_zm.shape).copy()
  if not np.allclose(lat_model, ic.lat.values, atol=1e-3) if len(lat_model) == len(ic.lat) else True:
    t_zm = np.stack([np.interp(lat_model, ic.lat.values, row) for row in t_zm])  # other resolutions
    print(f'IC interpolated in latitude to {len(lat_model)} rows', flush=True)
  t_nodal = np.broadcast_to(t_zm[:, None, :], (t_zm.shape[0],) + sin_lat.shape)
  t_nd = physics_specs.nondimensionalize(t_nodal * units.degK)
  t_var = (t_nd - np.asarray(ref_temps)[:, None, None]).astype(np.float32)
  print(f'IC ({A.ic}): T {t_zm.min():.1f}-{t_zm.max():.1f} K, at rest', flush=True)
  return dataclasses.replace(state, temperature_variation=coords.horizontal.to_modal(t_var))


def main():
  coords = dinosaur.coordinate_systems.CoordinateSystem(
      horizontal=dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=A.trunc, gaussian_nodes={42: 32, 85: 64, 170: 128}[A.trunc]),
      vertical=(jgu.SB81SigmaCoordinates if A.core == 'hybrid' else dinosaur.sigma_coordinates.SigmaCoordinates)(isca_matched_boundaries(40, 4.5)))
  physics_specs = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
      radius_si=REDUCED_RADIUS, angular_velocity_si=REDUCED_OMEGA,
      gravity_acceleration_si=REDUCED_GRAVITY, scale=REDUCED_SCALE,
      ideal_gas_constant_si=3750.0 * units.J / units.kg / units.degK,
      kappa_si=0.3034 * units.dimensionless)
  state, ref_temps, orography = jgu.initial_state(coords, physics_specs, p0=P0)
  if A.ref_t == 'icgm':
    ic = xr.open_dataset(ISCA_IC_FILE, decode_times=False)
    w = np.cos(np.deg2rad(ic.lat.values))
    t_gm = (ic['t'].mean('lon').values * w).sum(1) / w.sum()
    ref_temps = np.asarray(physics_specs.nondimensionalize(t_gm * units.degK), dtype=np.float32)
    print(f'reference T = IC global mean, {t_gm.min():.1f}-{t_gm.max():.1f} K', flush=True)
  if A.from_ckpt:
    state, _ = jgu.load_checkpoint(A.from_ckpt)
    start = f'checkpoint {A.from_ckpt}'
  elif A.phase == 'main':
    state, _ = jgu.load_checkpoint(SPINUP_CKPT)
    start = f'spin-up checkpoint {SPINUP_CKPT}'
  else:
    state = isca_ic(state, coords, physics_specs, ref_temps)
    start = f"{'global-mean T(p) of' if A.ic == 'gm' else 'zonal-mean T of'} col_240_0.0.nc, at rest"
  total = A.days - (SPINUP_DAYS if (A.phase == 'main' and not A.from_ckpt) else 0)
  flux = dinosaur.grey_radiation.legendre_p2_internal_flux(
      FLUX0 * units.W / units.m**2, A.del_flux * units.W / units.m**2)
  equations = list(jgu.build_model_equations(
      'grey_radiation', coords, physics_specs, ref_temps, orography, P0,
      drag_kwargs=DRAG_KWARGS, forcing_kwargs={'flux_heat_gp': flux}))
  if not A.no_sponge:
    equations.append(IscaRayleighSponge(coords, physics_specs, P0.to(units.pascal).magnitude))
  if A.core == 'hybrid':
    hybrid_coords = dinosaur.coordinate_systems.CoordinateSystem(
        horizontal=coords.horizontal,
        vertical=dinosaur.hybrid_coordinates.HybridCoordinates.from_sigma_levels(coords.vertical))
    equations[0] = dinosaur.primitive_equations.PrimitiveEquationsHybrid(
        ref_temps, orography, hybrid_coords, physics_specs, reference_surface_pressure=P0.to(units.pascal))
  extra = None
  if A.vdiff:
    extra = [dinosaur.vertical_diffusion.make_step_filter(
        coords, physics_specs, ref_temps, dt_si=A.dt_min * units.minute,
        rich_prandtl=0.0 if A.vdiff_mode == 'heat' else 1.0, diffuse_heat=A.vdiff_mode != 'momentum',
        dissipative_heating=A.vdiff_dissheat, isca_heights=A.vdiff_isca_heights)]
  print(f'vdiff={A.vdiff}; save every {A.save_days} d', flush=True)
  print(f'{NAME}: phase={A.phase}, {total} d of this phase, dt={A.dt_min} min, del_flux={A.del_flux}, '
        f'start={start}; drag={DRAG_KWARGS}; sponge on; kappa={physics_specs.kappa:.4f}; '
        f'devices={jax.devices()}; dinosaur={dinosaur.__file__}', flush=True)
  jgu.run_integration_chunked(
      equations, coords, physics_specs, state, ref_temps,
      output_dir=OUT, exp_name=NAME, dt_si=A.dt_min * units.minute,
      save_every=round(A.save_days * 86400) * units.s, checkpoint_every=round(A.ckpt_days * 86400) * units.s,
      total_time=total * units.day, resume=True,
      **(dict(filter_type='exponential', filter_tau=physics_specs.nondimensionalize(7200 * units.s),
              filter_order=2, filter_cutoff=60 / 85) if A.isca_filter else dict(filter_type='per_field_diffusion_keheat' if A.keheat else 'per_field_diffusion',
                   **({'vor_tau': A.vor_tau_h * units.hour} if A.vor_tau_h else {}), **({'vor_order': A.vor_order} if A.vor_order else {}), **({'div_order': A.div_order} if A.div_order else {}), **({'div_tau': A.div_tau_h * units.hour} if A.div_tau_h else {}), **({'temp_order': A.temp_order} if A.temp_order else {}), **({'temp_tau': A.temp_tau_h * units.hour} if A.temp_tau_h else {}),
                   **({'edge_n0': A.edge_n0, 'edge_tau': A.edge_tau_h * units.hour} if A.edge_n0 else {}))),
      extra_filters=extra, t00_offset=A.t00_offset,
      **({'ke_return': 'uniform'} if A.keheat_uniform else {}))


if __name__ == '__main__':
  main()
