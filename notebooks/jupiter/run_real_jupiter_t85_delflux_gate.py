"""Stage-2 gate: real-Jupiter T85 with a latitude-dependent internal heat flux
(Isca's Legendre-P2 del_flux form), with Isca's upper-level sponge.

Two drag masks (Stephen/director, 2026-11-10):
  sl   -- Schneider & Liu (2009)-style: drag only poleward of 16.3 deg
          (cos(lat) <= 0.96, MHD drag confined within 0.96 R_J), 0.05 /day.
          S&L: "having a sufficiently wide region of vanishing or very weak
          drag around the equator is necessary" for superrotation.
  full -- drag everywhere (kf = 1/10 d), the configuration validated
          against Isca at T85 (jet_discrepancy.md).
Isca's original reference mask (rc = 0.84, i.e. drag-free within 32.9 deg,
1/10 d) sits between these two.

Real Jupiter radius/rotation/gravity (dinosaur defaults), Isca kappa/R,
grey radiation (5.7 W/m2 mean internal flux) + dry convection, 40 levels,
3 bar, per-field diffusion, dt = 20 min. Starts at rest from the
cos-weighted global-mean T(p) of Isca's col_240_0.0.nc.

Usage: python run_real_jupiter_t85_delflux_gate.py MASK DAYS [DEL_FLUX]
"""

import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import dinosaur
import dinosaur.grey_radiation
import dinosaur.rayleigh_bottom_drag
import numpy as np
import xarray as xr
import jupiter_gcm_utils as jgu

units = dinosaur.scales.units
MASK, DAYS = sys.argv[1], int(sys.argv[2])
DEL_FLUX = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
DT_MIN = 20.0
P0 = 3e5 * units.pascal
FLUX0 = 5.7
ISCA_IC_FILE = ('/home/links/sit204/Isca/exp/moist_giant_planet/column_version/'
                'mk4/int_flux_sweep/lw_int_flux/input/col_240_0.0.nc')
DRAG = {
    'sl': {'kf': 0.05 / units.day, 'sigma_b': 0.85, 'zero_eq_drag': True,
           'rc': 0.96, 'do_energy_conserv_ray': True},
    'full': {'kf': 1 / (10 * units.day), 'sigma_b': 0.85, 'zero_eq_drag': False,
             'rc': 0.84, 'do_energy_conserv_ray': True},
}[MASK]
SPONGE_PBOTTOM_PA = 16000.0
SPONGE_TIMESCALE = 0.5 * units.day
EXP_NAME = f'real_jupiter_t85_sponge_drag{MASK}_del_flux_{DEL_FLUX:g}'
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs', EXP_NAME)


class IscaRayleighSponge(dinosaur.rayleigh_bottom_drag.RayleighBottomDrag):
  """Isca's damping_driver upper-level sponge (copy of the T85 validation one)."""

  def __init__(self, coords, physics_specs, p_surface_pa):
    super().__init__(coords, physics_specs, kf=1 / SPONGE_TIMESCALE,
                     zero_eq_drag=False, do_energy_conserv_ray=True)
    b = np.asarray(coords.vertical.boundaries)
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


def main():
  coords = dinosaur.coordinate_systems.CoordinateSystem(
      horizontal=dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=85, gaussian_nodes=64),
      vertical=dinosaur.sigma_coordinates.SigmaCoordinates(isca_matched_boundaries(40, 4.5)),
  )
  physics_specs = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
      ideal_gas_constant_si=3750.0 * units.J / units.kg / units.degK,
      kappa_si=0.3034 * units.dimensionless,
  )
  state, ref_temps, orography = jgu.initial_state(coords, physics_specs, p0=P0)
  if not os.path.exists(os.path.join(OUTPUT_DIR, EXP_NAME + '_checkpoint.npz')):
    ic = xr.open_dataset(ISCA_IC_FILE, decode_times=False)
    w = np.cos(np.deg2rad(ic.lat.values))
    t_gm = (ic['t'].mean('lon').values * w).sum(1) / w.sum()
    _, sin_lat = coords.horizontal.nodal_mesh
    t_nd = physics_specs.nondimensionalize(t_gm * units.degK)[:, None, None] * np.ones((1,) + sin_lat.shape)
    state = dataclasses.replace(state, temperature_variation=coords.horizontal.to_modal(
        (t_nd - np.asarray(ref_temps)[:, None, None]).astype(np.float32)))
  flux = dinosaur.grey_radiation.legendre_p2_internal_flux(
      FLUX0 * units.W / units.m**2, DEL_FLUX * units.W / units.m**2)
  equations = list(jgu.build_model_equations(
      'grey_radiation', coords, physics_specs, ref_temps, orography, P0,
      drag_kwargs=DRAG, forcing_kwargs={'flux_heat_gp': flux}))
  equations.append(IscaRayleighSponge(coords, physics_specs, P0.to(units.pascal).magnitude))
  print(f'{EXP_NAME}: drag={DRAG}; del_flux={DEL_FLUX}; dt={DT_MIN} min; sponge on; '
        f'dinosaur from {dinosaur.__file__}', flush=True)
  jgu.run_integration_chunked(
      equations, coords, physics_specs, state, ref_temps,
      output_dir=OUTPUT_DIR, exp_name=EXP_NAME, dt_si=DT_MIN * units.minute,
      save_every=10 * units.day, checkpoint_every=50 * units.day,
      total_time=DAYS * units.day, filter_type='per_field_diffusion', resume=True,
  )


if __name__ == '__main__':
  main()
