"""Side test (separate from the unmodified main comparison): does adding
Isca's upper-level Rayleigh sponge to dinosaur remove its polar
upper-atmosphere cold bias?

Branches from the final checkpoint of the main Isca-state-initialised T85
run (`run_grey_radiation_t85_drag_zeroeq_iscaIC.py`, phase `main`) and
continues it with one extra term, Isca's `damping_driver` sponge as
configured in the reference run (`do_rayleigh=.true., trayfric=-0.5,
sponge_pbottom=16000., do_conserve_energy=.true.`; see
`src/atmos_param/damping_driver/damping_driver.f90`, subroutine `rayleigh`):

    for p_full < p_b:  du/dt = -k(p) u,  dv/dt = -k(p) v,
    k(p) = (1 / 0.5 day) * ((p_b - p) / p_b)**2,   p_b = 0.16 bar,

plus frictional heating k (u^2 + v^2) / cp (the continuous-time form of
Isca's energy-conservation term, as for `RayleighBottomDrag`).
Simplification: p uses the reference surface pressure (3 bar) rather than
the local one, so the coefficient is fixed in time; the surface pressure
varies by under 1 %.

The control is the main run itself, whose temperature drifts by only
~0.07 K per 1000 days at this point.

Variant `vdiff` also adds Isca's vertical diffusion (young_read free-
atmosphere scheme, Ri_crit = 3, 6 h timescale) of heat AND momentum:
the 3D reference uses `rich_prandtl = 1.0` (run0150/input.nml), so
K_m = K_t. dinosaur's 3D filter previously diffused heat only.

This is a response-direction test (~1000 days), not an equilibrium.

Variants `*_isck` use Isca's kappa = 0.3034 and R = 3750 J/kg/K (cp = 12,360)
instead of dinosaur's defaults (0.29, 3770; cp = 13,000), and split the
vertical diffusion into heat-only and momentum-only.

Usage: python run_grey_radiation_t85_iscaIC_sponge_test.py VARIANT DAYS
       VARIANT in sponge, vdiff, sponge_isck, vheat_isck, vmom_isck, filter_isck
       (filter_isck: Isca's exact exponential_cutoff spectral filter instead of
       per_field_diffusion)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Use the dinosaur package from this checkout (e.g. a git worktree), not
# whichever checkout the environment's editable install points at.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import dinosaur
import dinosaur.vertical_diffusion
import jax
import numpy as np
import jupiter_gcm_utils as jgu

units = dinosaur.scales.units

VARIANT = sys.argv[1]
VARIANTS = {  # name: (experiment suffix, vertical diffusion, use Isca's kappa/R)
    'sponge': ('_SPONGE_TEST', None, False),
    'vdiff': ('_SPONGE_VDIFF_TEST', 'heat+momentum', False),
    'sponge_isck': ('_SPONGE_ISCAKAPPA_TEST', None, True),
    'vheat_isck': ('_SPONGE_VHEAT_ISCAKAPPA_TEST', 'heat', True),
    'vmom_isck': ('_SPONGE_VMOM_ISCAKAPPA_TEST', 'momentum', True),
    'filter_isck': ('_SPONGE_ISCAFILTER_ISCAKAPPA_TEST', None, True),
    'dt300': ('_DT300_TEST', None, False),
    'dragfull': ('_DRAGFULL_TEST', None, False),
    'dragfull_sponge': ('_DRAGFULL_SPONGE_TEST', None, False),
    'dragfull_sponge_isck': ('_DRAGFULL_SPONGE_ISCAKAPPA_TEST', None, True),
    # Schneider & Liu (2009) drag mask (poleward of 16.3 deg, 0.05/day) + sponge, from 40k
    'sl_sponge': ('_SLDRAG_SPONGE_TEST', None, False),
    # same, but spun up from REST (global-mean T(p) of the Isca IC, no winds) -- hysteresis test
    'sl_sponge_rest': ('_SLDRAG_SPONGE_FROMREST', None, False),
}
# dt300: the UNMODIFIED main configuration (no sponge, dinosaur kappa/cp,
# per-field filter) at half the time step -- a numerics discriminant.
NO_SPONGE = VARIANT in ('dt300', 'dragfull')
# dragfull: the UNMODIFIED main configuration but zero_eq_drag=False (drag at
# all latitudes), to pair with Isca's equilibrated drag_full run (Stephen, 2026-11-10).
# Isca's exponential_cutoff (cutoff_wn=60 of 85, damping_order=4, 7200 s) in
# dinosaur's exponential_step_filter convention (order = damping_order / 2).
ISCA_FILTER = VARIANT == 'filter_isck'
if VARIANT not in VARIANTS:
  raise ValueError(f'variant must be one of {list(VARIANTS)}, got {VARIANT!r}')
SUFFIX, VDIFF, ISCA_KAPPA = VARIANTS[VARIANT]
TOTAL_TIME = int(sys.argv[2]) * units.day
MAX_WAVENUMBER = 85
GAUSSIAN_NODES = 64
LAYERS = 40
SCALE_HEIGHTS = 4.5
P0 = 3e5 * units.pascal
DT = (5 if VARIANT == 'dt300' else 10) * units.minute
SAVE_EVERY = 10 * units.day
CHECKPOINT_EVERY = 50 * units.day

SPONGE_PBOTTOM_PA = 16000.0
SPONGE_TIMESCALE = 0.5 * units.day

DRAG_KWARGS = {
    'kf': 0.05 / units.day if VARIANT.startswith('sl_sponge') else 1 / (10 * units.day),
    'sigma_b': 0.85,
    'zero_eq_drag': not VARIANT.startswith('dragfull'),
    'rc': 0.96 if VARIANT.startswith('sl_sponge') else 0.84,
    'do_energy_conserv_ray': True,
}

REDUCED_RADIUS = 25559e3 * units.m
REDUCED_OMEGA = 1.0124e-4 / units.s
REDUCED_GRAVITY = 7.77 * units.m / units.s**2
REDUCED_SCALE = dinosaur.scales.Scale(
    REDUCED_RADIUS, 1 / (2 * REDUCED_OMEGA), 1 * units.kilogram, 1 * units.degK
)

MAIN_NAME = 'grey_radiation_t85_drag_zeroeq_iscagrid_iscaIC_3bar_del_flux_0.0'
EXP_NAME = MAIN_NAME + SUFFIX
RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')
OUTPUT_DIR = os.path.join(RUNS, EXP_NAME)
MAIN_CHECKPOINT = os.path.join(RUNS, MAIN_NAME, MAIN_NAME + '_checkpoint.npz')
if VARIANT.startswith('dragfull_sponge'):  # branch from the END of the 15,000-d dragfull run
  _DF = MAIN_NAME + '_DRAGFULL_TEST'
  MAIN_CHECKPOINT = os.path.join(RUNS, _DF, _DF + '_checkpoint.npz')


class IscaRayleighSponge(dinosaur.rayleigh_bottom_drag.RayleighBottomDrag):
  """Isca's `damping_driver` upper-level sponge, same tendency code as the
  near-surface drag but with Isca's pressure profile and no latitude mask."""

  def __init__(self, coords, physics_specs, p_surface_pa):
    super().__init__(
        coords, physics_specs, kf=1 / SPONGE_TIMESCALE,
        zero_eq_drag=False, do_energy_conserv_ray=True,
    )
    b = np.asarray(coords.vertical.boundaries)
    p = np.empty(len(b) - 1)  # Isca's pfull (log-mean; top layer b[1]/e)
    p[0] = b[1] / np.e
    p[1:] = (b[2:] - b[1:-1]) / np.log(b[2:] / b[1:-1])
    p = p * p_surface_pa
    profile = np.where(p < SPONGE_PBOTTOM_PA,
                       ((SPONGE_PBOTTOM_PA - p) / SPONGE_PBOTTOM_PA) ** 2, 0.0)
    self.profile = profile[:, np.newaxis, np.newaxis]

  def drag_coeff(self):
    return self.kf * self.profile * np.ones_like(self.lat)


def isca_matched_boundaries(n, scale_heights):
  b = np.zeros(n + 1)
  b[n] = 1.0
  for i in range(1, n):
    b[i] = np.exp(-scale_heights * (n - i) / n)
  return b


ISCA_IC_FILE = ('/home/links/sit204/Isca/exp/moist_giant_planet/column_version/'
                'mk4/int_flux_sweep/lw_int_flux/input/col_240_0.0.nc')


def _rest_state(coords, physics_specs, ref_temps):
  """Rest state with the cos-weighted global-mean T(p) of the Isca IC (as the main run's spin-up)."""
  import dataclasses
  import xarray as xr
  state, _, _ = jgu.initial_state(coords, physics_specs, p0=P0)
  ic = xr.open_dataset(ISCA_IC_FILE, decode_times=False)
  w = np.cos(np.deg2rad(ic.lat.values))
  t_gm = (ic['t'].mean('lon').values * w).sum(1) / w.sum()
  _, sin_lat = coords.horizontal.nodal_mesh
  t_nd = physics_specs.nondimensionalize(t_gm * units.degK)[:, None, None] * np.ones((1,) + sin_lat.shape)
  print(f'from-rest IC: global-mean T(p) {t_gm.min():.1f}-{t_gm.max():.1f} K', flush=True)
  return dataclasses.replace(state, temperature_variation=coords.horizontal.to_modal(
      (t_nd - np.asarray(ref_temps)[:, None, None]).astype(np.float32)))


def main():
  print(f'jax devices: {jax.devices()}', flush=True)
  horizontal = dinosaur.spherical_harmonic.Grid.construct(
      max_wavenumber=MAX_WAVENUMBER, gaussian_nodes=GAUSSIAN_NODES
  )
  vertical = dinosaur.sigma_coordinates.SigmaCoordinates(
      isca_matched_boundaries(LAYERS, SCALE_HEIGHTS)
  )
  coords = dinosaur.coordinate_systems.CoordinateSystem(
      horizontal=horizontal, vertical=vertical
  )
  physics_specs = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
      radius_si=REDUCED_RADIUS,
      angular_velocity_si=REDUCED_OMEGA,
      gravity_acceleration_si=REDUCED_GRAVITY,
      scale=REDUCED_SCALE,
      **({'ideal_gas_constant_si': 3750.0 * units.J / units.kg / units.degK,
          'kappa_si': 0.3034 * units.dimensionless} if ISCA_KAPPA else {}),
  )

  _, ref_temps, orography = jgu.initial_state(coords, physics_specs, p0=P0)
  if VARIANT == 'sl_sponge_rest':
    state = _rest_state(coords, physics_specs, ref_temps)
    meta = {'chunks_completed': 0, 'checkpoint_every_days': 0}
  else:
    state, meta = jgu.load_checkpoint(MAIN_CHECKPOINT)
  print(f"branching from main-run checkpoint after "
        f"{meta['chunks_completed'] * meta['checkpoint_every_days']:.0f} main-phase days "
        f"(+300 spin-up days)", flush=True)

  equations = jgu.build_model_equations(
      'grey_radiation', coords, physics_specs, ref_temps, orography, P0,
      drag_kwargs=DRAG_KWARGS,
  )
  sponge = IscaRayleighSponge(coords, physics_specs, P0.to(units.pascal).magnitude)
  print('sponge profile k/k_max on the', int((sponge.profile > 0).sum()), 'damped levels:',
        np.round(sponge.profile.ravel()[sponge.profile.ravel() > 0], 3).tolist(), flush=True)
  equations = list(equations) + ([] if NO_SPONGE else [sponge])
  extra_filters = None
  if VDIFF is not None:
    extra_filters = [dinosaur.vertical_diffusion.make_step_filter(
        coords, physics_specs, ref_temps, dt_si=DT,
        rich_prandtl=0.0 if VDIFF == 'heat' else 1.0,
        diffuse_heat=VDIFF != 'momentum')]
  print(f'variant={VARIANT}; drag={DRAG_KWARGS}; dt={DT}; sponge={not NO_SPONGE}; isca_filter={ISCA_FILTER}; vdiff={VDIFF}; kappa={physics_specs.kappa:.4f}; dinosaur package: {dinosaur.__file__}', flush=True)

  jgu.run_integration_chunked(
      equations,
      coords,
      physics_specs,
      state,
      ref_temps,
      output_dir=OUTPUT_DIR,
      exp_name=EXP_NAME,
      dt_si=DT,
      save_every=SAVE_EVERY,
      checkpoint_every=CHECKPOINT_EVERY,
      total_time=TOTAL_TIME,
      resume=True,
      extra_filters=extra_filters,
      **(dict(filter_type='exponential',
              filter_tau=physics_specs.nondimensionalize(7200 * units.s),
              filter_order=2, filter_cutoff=60 / 85)
         if ISCA_FILTER else dict(filter_type='per_field_diffusion')),
  )


if __name__ == '__main__':
  main()
