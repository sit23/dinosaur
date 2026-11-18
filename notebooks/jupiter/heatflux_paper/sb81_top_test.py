"""(C) item 1 test: does the upstream hybrid (Simmons-Burridge; top alpha_1 = 1 as in Isca) core survive the Isca-IC start-up
that collapses the polar top in the sigma core? Isca IC (zonal-mean T, at rest), dt 5 min, DAYS days, output every 0.25 d.
python sb81_top_test.py CORE SET OUTDIR    CORE: sigma | hybrid    SET: dyn_sponge | full (dyn, rad, conv, drag, sponge)
Physics are built on the sigma coordinates; with a = 0 the interface pressures are identical (full-level p differs)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); JUP = os.path.dirname(HERE)
sys.path.insert(0, JUP); sys.path.insert(0, os.path.dirname(os.path.dirname(JUP))); os.chdir(JUP)
core, sset, out = sys.argv[1], sys.argv[2], sys.argv[3]; days = float(os.environ.get('DAYS', 5))
sys.argv = ['run_t85_smallJ_validated.py', 'spinup', '10', '5', '--ic', os.environ.get('IC', 'isca')]
exec(open('run_t85_smallJ_validated.py').read().replace("if __name__ == '__main__':\n  main()", ''))
coords = dinosaur.coordinate_systems.CoordinateSystem(
    horizontal=dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=85, gaussian_nodes=64),
    vertical=dinosaur.sigma_coordinates.SigmaCoordinates(isca_matched_boundaries(40, 4.5)))
ps_ = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
    radius_si=REDUCED_RADIUS, angular_velocity_si=REDUCED_OMEGA, gravity_acceleration_si=REDUCED_GRAVITY,
    scale=REDUCED_SCALE, ideal_gas_constant_si=3750.0 * units.J / units.kg / units.degK, kappa_si=0.3034 * units.dimensionless)
state, ref_temps, orography = jgu.initial_state(coords, ps_, p0=P0)
state = isca_ic(state, coords, ps_, ref_temps)
flux = dinosaur.grey_radiation.legendre_p2_internal_flux(FLUX0 * units.W / units.m**2, 0.0 * units.W / units.m**2)
eq = list(jgu.build_model_equations('grey_radiation', coords, ps_, ref_temps, orography, P0,
                                    drag_kwargs=DRAG_KWARGS, forcing_kwargs={'flux_heat_gp': flux}))
eq.append(IscaRayleighSponge(coords, ps_, P0.to(units.pascal).magnitude))     # [dyn, rad, conv, drag, sponge]
if core == 'hybrid':
  hc = dinosaur.coordinate_systems.CoordinateSystem(horizontal=coords.horizontal,
       vertical=dinosaur.hybrid_coordinates.HybridCoordinates.from_sigma_levels(coords.vertical))
  eq[0] = dinosaur.primitive_equations.PrimitiveEquationsHybrid(ref_temps, orography, hc, ps_,
          reference_surface_pressure=P0.to(units.pascal))
eqs = [eq[i] for i in {'dyn_sponge': [0, 4], 'full': [0, 1, 2, 3, 4]}[sset]]
print(core, sset, [type(e).__name__ for e in eqs], dinosaur.__file__, flush=True)
jgu.run_integration_chunked(eqs, coords, ps_, state, ref_temps, output_dir=os.path.join(out, f'{core}_{sset}'),
    exp_name=f'sb81_{core}_{sset}', dt_si=5 * units.minute, save_every=6 * 3600 * units.s,
    checkpoint_every=days * units.day, total_time=days * units.day, resume=False, filter_type='per_field_diffusion')
