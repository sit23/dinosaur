"""Lian & Showman (2008) mode B, T85, like-for-like eddy-KE recheck against Isca (D52, 2026-11-23).
Pre-registration: heatflux_paper/ls_recheck/PREREG_LS.md. Variants:
  D1  hybrid (SB81) core, per-field high-wavenumber filter (paper defaults), option A (uniform KE return), t00_offset
  D2  sigma core, otherwise as D1 (isolates the core)
  D3  hybrid core, Isca-matched high-wavenumber filter: del^8 on vor, div, T; rate = coeff*(n(n+1)/85*86)^4 with coeff = 1/2.4 h,
      i.e. dinosaur tau = 2.4 h * (85*86/(86*87))^4 (dinosaur normalises by the padding row n = 86); option A, t00_offset
Levels: Isca's own 60-level uneven_sigma boundaries (bk from the summer Isca L&S output). 5-day instantaneous snapshots throughout.
Usage: python run_ls_recheck.py D1|D2|D3 DAYS   (output to $DINO_RUNS_DIR)"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import numpy as np, jax, dinosaur, jupiter_gcm_utils as jgu
units = dinosaur.scales.units
V, DAYS = sys.argv[1], int(sys.argv[2]); assert V in ('D1', 'D2', 'D3')
P0 = 25e5 * units.pascal; DT = 5 * units.minute
BK = np.load(os.path.join(HERE, 'heatflux_paper/ls_recheck/isca_ls_bk60.npy'))
NAME = f'ls_recheck_modeB_t85_{V}'
OUT = os.path.join(os.environ.get('DINO_RUNS_DIR', os.path.join(HERE, 'runs')), NAME)
def main():
  hybrid = V in ('D1', 'D3')
  vertical = (jgu.SB81SigmaCoordinates if hybrid else dinosaur.sigma_coordinates.SigmaCoordinates)(BK)
  coords = dinosaur.coordinate_systems.CoordinateSystem(
      horizontal=dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=85, gaussian_nodes=64), vertical=vertical)
  physics_specs = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si()  # Jupiter constants in this fork (checked)
  state, ref_temps, orography = jgu.initial_state(coords, physics_specs, p0=P0)
  equations = jgu.build_model_equations('lian_showman', coords, physics_specs, ref_temps, orography, P0,
      forcing_kwargs=dict(mode='B', dTy=2.6 * units.degK, p_forcing_top=10e5 * units.pascal))
  if hybrid:
    hc = dinosaur.coordinate_systems.CoordinateSystem(horizontal=coords.horizontal,
        vertical=dinosaur.hybrid_coordinates.HybridCoordinates.from_sigma_levels(coords.vertical))
    equations[0] = dinosaur.primitive_equations.PrimitiveEquationsHybrid(ref_temps, orography, hc, physics_specs, reference_surface_pressure=P0.to(units.pascal))
  filt = {}
  if V == 'D3':
    tau = 2.4 * (85 * 86 / (86 * 87)) ** 4 * units.hour
    filt = dict(div_tau=tau, div_order=4, vor_tau=tau, vor_order=4, temp_tau=tau, temp_order=4)
  print(f'{NAME}: {DAYS} d, core={"hybrid" if hybrid else "sigma"}, filter={filt or "per-field defaults"}, levels=Isca bk60, '
        f'devices={jax.devices()}, dinosaur={dinosaur.__file__}', flush=True)
  jgu.run_integration_chunked(equations, coords, physics_specs, state, ref_temps, output_dir=OUT, exp_name=NAME, dt_si=DT,
      save_every=5 * units.day, checkpoint_every=50 * units.day, total_time=DAYS * units.day,
      filter_type='per_field_diffusion_keheat', ke_return='uniform', t00_offset=True, resume=True, **filt)
if __name__ == '__main__':
  main()
