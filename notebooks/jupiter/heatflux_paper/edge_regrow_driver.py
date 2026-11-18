"""Edge-mode regrowth with components switched off. From a checkpoint (e.g. with the n >= 81 band zeroed), integrate 10 d
with the per-field filter and a subset of the equations. python edge_regrow_driver.py CKPT DEL_FLUX VARIANT OUTDIR
VARIANT: dyn | dyn_rad | dyn_conv | dyn_drag_sponge | dyn_rad_conv | all"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); JUP = os.path.dirname(HERE)
sys.path.insert(0, JUP); sys.path.insert(0, os.path.dirname(os.path.dirname(JUP))); os.chdir(JUP)
ck, dflux, var, out = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
days = float(os.environ.get('DAYS', 10))
sys.argv = ['run_t85_smallJ_validated.py', 'spinup', '10', '5']
exec(open('run_t85_smallJ_validated.py').read().replace("if __name__ == '__main__':\n  main()", ''))
coords = dinosaur.coordinate_systems.CoordinateSystem(
    horizontal=dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=85, gaussian_nodes=64),
    vertical=dinosaur.sigma_coordinates.SigmaCoordinates(isca_matched_boundaries(40, 4.5)))
ps_ = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
    radius_si=REDUCED_RADIUS, angular_velocity_si=REDUCED_OMEGA, gravity_acceleration_si=REDUCED_GRAVITY,
    scale=REDUCED_SCALE, ideal_gas_constant_si=3750.0 * units.J / units.kg / units.degK, kappa_si=0.3034 * units.dimensionless)
_, ref_temps, orography = jgu.initial_state(coords, ps_, p0=P0)
state, _ = jgu.load_checkpoint(ck)
flux = dinosaur.grey_radiation.legendre_p2_internal_flux(FLUX0 * units.W / units.m**2, dflux * units.W / units.m**2)
eq = list(jgu.build_model_equations('grey_radiation', coords, ps_, ref_temps, orography, P0,
                                    drag_kwargs=DRAG_KWARGS, forcing_kwargs={'flux_heat_gp': flux}))
eq.append(IscaRayleighSponge(coords, ps_, P0.to(units.pascal).magnitude))   # [dyn, rad, conv, drag, sponge]
sel = {'dyn': [0], 'dyn_rad': [0, 1], 'dyn_conv': [0, 2], 'dyn_drag_sponge': [0, 3, 4], 'dyn_rad_conv': [0, 1, 2], 'all': [0, 1, 2, 3, 4]}[var]
eqs = [eq[i] for i in sel]; print(var, [type(e).__name__ for e in eqs], flush=True)
jgu.run_integration_chunked(eqs, coords, ps_, state, ref_temps, output_dir=os.path.join(out, var), exp_name=f'edge_{var}',
    dt_si=5 * units.minute, save_every=6 * 3600 * units.s, checkpoint_every=days * units.day, total_time=days * units.day,
    resume=False, filter_type='per_field_diffusion')
