"""Standard Earth Held-Suarez, T42, KE recheck against Isca (PREREG: heatflux_paper/hs_recheck/PREREG_HS.md). Variants:
  H1 hybrid core, paper per-field high-wavenumber filter; H3 hybrid core, Isca-matched all-field del^8 (tau = 2.4 h*(42*43/(43*44))^4).
Option A (uniform return of high-wavenumber-filter KE loss) + t00_offset. Levels: Isca's 25-level bk (hs_recheck/isca_hs_bk25.npy).
Usage: python run_hs_recheck.py H1|H3 DAYS"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import numpy as np, jax, dinosaur, jupiter_gcm_utils as jgu
units = dinosaur.scales.units
V, DAYS = sys.argv[1], int(sys.argv[2]); assert V in ('H1', 'H3')
P0 = 1e5 * units.pascal; DT = 10 * units.minute
BK = np.load(os.path.join(HERE, 'heatflux_paper/hs_recheck/isca_hs_bk25.npy'))
NAME = f'hs_recheck_t42_{V}'
OUT = os.path.join(os.environ.get('DINO_RUNS_DIR', os.path.join(HERE, 'runs')), NAME)
def main():
  vertical = jgu.SB81SigmaCoordinates(BK)
  physics_specs = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(   # EARTH constants (Isca constants_mod)
      radius_si=6371e3 * units.m, angular_velocity_si=7.2921150e-5 / units.s, gravity_acceleration_si=9.80 * units.m / units.s**2,
      ideal_gas_constant_si=287.04 * units.J / units.kg / units.degK, kappa_si=(2 / 7) * units.dimensionless)
  coords = dinosaur.coordinate_systems.CoordinateSystem(
      horizontal=dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=42, gaussian_nodes=32, radius=physics_specs.radius), vertical=vertical)
  state, ref_temps, orography = jgu.initial_state(coords, physics_specs, p0=P0)
  equations = jgu.build_model_equations('held_suarez', coords, physics_specs, ref_temps, orography, P0)
  hc = dinosaur.coordinate_systems.CoordinateSystem(horizontal=coords.horizontal,
      vertical=dinosaur.hybrid_coordinates.HybridCoordinates.from_sigma_levels(coords.vertical))
  equations[0] = dinosaur.primitive_equations.PrimitiveEquationsHybrid(ref_temps, orography, hc, physics_specs, reference_surface_pressure=P0.to(units.pascal))
  filt = {}
  if V == 'H3':
    tau = 2.4 * (42 * 43 / (43 * 44)) ** 4 * units.hour
    filt = dict(div_tau=tau, div_order=4, vor_tau=tau, vor_order=4, temp_tau=tau, temp_order=4)
  print(f'{NAME}: {DAYS} d, filter={filt or "per-field defaults"}, levels=Isca bk25, R={physics_specs.dimensionalize(physics_specs.radius, units.km)}, devices={jax.devices()}', flush=True)
  jgu.run_integration_chunked(equations, coords, physics_specs, state, ref_temps, output_dir=OUT, exp_name=NAME, dt_si=DT,
      save_every=5 * units.day, checkpoint_every=50 * units.day, total_time=DAYS * units.day,
      filter_type='per_field_diffusion_keheat', ke_return='uniform', t00_offset=True, resume=True, **filt)
if __name__ == '__main__':
  main()
