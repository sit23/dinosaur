"""Same as `run_grey_radiation_t85_1000day.py` (T85, 3 bar, `del_flux=0.0`,
no vertical diffusion, small-Jupiter parameters), except `filter_type=
'exponential'` with parameters chosen to match Isca's actual spectral
damping exactly, instead of the SPEEDY-style `'per_field_diffusion'` used
everywhere else in this project.

Context (Stephen, 2026-09-11, before heading away for the weekend): a
second, independent candidate explanation for the grey-radiation gap,
alongside the missing vertical-diffusion term -- isolate it as its own A/B
test (no diffusion here, matching the existing no-diffusion baseline in
every other respect) rather than conflating it with the diffusion fix.

Isca's matched T85 reference run (`small_giant_planet_t85_low_diss_consv_
energy_del_flux_0.0`) namelist:
  spectral_dynamics_nml: cutoff_wn=60, damping_option='exponential_cutoff',
    damping_order=4, damping_coeff=0.00013889 (= 1/7200s), num_fourier=85,
    num_spherical=86 (T85)

Isca's `exponential_cutoff` shape function (`spectral_damping.F90`):
  damping(n) = 0                                            for n <= 60
  damping(n) = ((sqrt(eigen(n)) - sqrt(eigen(60)))
                / (sqrt(eigen(85)) - sqrt(eigen(60))))**4    for n > 60
applied as an implicit correction at rate `damping_coeff` at full strength
(n=85) -- i.e. `damping_coeff` is the e-folding damping *rate* at the
truncation limit, so `1/damping_coeff = 7200s` is the corresponding
e-folding *timescale*.

dinosaur's `time_integration.exponential_step_filter` has the same
hard-cutoff-then-power-law shape:
  exp(-attenuation * ((k - cutoff) / (1 - cutoff))**(2*order))
  where k = total_wavenumber / max_total_wavenumber, attenuation = dt/tau.

Translation (verified numerically against Isca's actual eigenvalue-ratio
formula, via `sqrt(eigen(n)) ~ sqrt(n*(n+1))`; the two shape functions
agree to within ~2.5e-6 across the whole T85 range once these are set):
  filter_cutoff = 60 / 85 = 0.70588  (Isca's cutoff_wn / max total wavenumber)
  filter_order  = 2                  (2*order = 4 = Isca's damping_order)
  filter_tau    = 7200s               (= 1/damping_coeff)

Compare this run's output against both
`run_grey_radiation_t85_1000day.py`'s existing no-diffusion/per_field
_diffusion baseline and Isca's reference -- isolates the *filter* as the
variable, independent of the separate vertical-diffusion fix tested in
`run_grey_radiation_with_diffusion_t85_del_flux_0.0.py`.

**Second, properly-reasoned "hardened" variant** (this file). The exact
-match run crashed at day 11,100/25,000 (sudden NaN, not a slow drift --
consistent with a hard-cutoff filter's known weakness: wavenumbers 0-59
get zero damping, so a coherent feature there has no warning before
suddenly aliasing into instability). A first retry
(`run_grey_radiation_expcutoff_hardened_t85_del_flux_0.0.py`) tried
`filter_order=4` (Isca-equivalent `damping_order=8`) intending to
*strengthen* near-cutoff damping -- this was backwards: for `x=(n-cutoff)/
(1-cutoff)` in (0,1), a *higher* power gives a *smaller* value, so it
actually *weakened* damping through most of the ramp, and crashed even
sooner (day 9,350). Caught, verified numerically, and corrected before
this retry: `filter_order=1` (Isca-equivalent `damping_order=2`, vs. the
exact match's `damping_order=4`) combined with `filter_tau=3600s` (half
of the exact match's `7200s`, i.e. double the damping rate at full
strength) -- checked numerically to be strictly stronger than the exact
-match filter at every wavenumber in the ramp *and* at full strength
before launching this run, not just asserted. `filter_cutoff=60/85`
unchanged -- the "zero damping below wavenumber 60" feature being tested
is untouched; only the strength of the ramp above it is increased. No
longer an exact numerical match to Isca's filter -- report it as that.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dinosaur
import jax
import jupiter_gcm_utils as jgu

units = dinosaur.scales.units

MAX_WAVENUMBER = 85
GAUSSIAN_NODES = 64
LAYERS = 40
SCALE_HEIGHTS = 4.5
P0 = 3e5 * units.pascal
DT = 10 * units.minute
SAVE_EVERY = 10 * units.day
CHECKPOINT_EVERY = 50 * units.day
TOTAL_TIME = 25000 * units.day  # matches the no-diffusion baseline's own equilibration point.

# Isca's exponential_cutoff filter, hardened -- see module docstring.
# Verified numerically (not just asserted) to be strictly stronger than the
# exact-match filter (order=2, tau=7200s) at every wavenumber in the ramp.
FILTER_CUTOFF = 60 / 85
FILTER_ORDER = 1  # was 2 in the exact-match run (Isca-equivalent damping_order 4 -> 2).
FILTER_TAU_SI = 3600 * units.s  # was 7200s -- 2x the damping rate at full strength.

REDUCED_RADIUS = 25559e3 * units.m
REDUCED_OMEGA = 1.0124e-4 / units.s
REDUCED_GRAVITY = 7.77 * units.m / units.s**2
REDUCED_SCALE = dinosaur.scales.Scale(
    REDUCED_RADIUS, 1 / (2 * REDUCED_OMEGA), 1 * units.kilogram, 1 * units.degK
)

# Distinct output dir/name from both earlier (crashed) attempts.
OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'runs',
    'grey_radiation_expcutoff_hardened2_t85_3bar_del_flux_0.0',
)
EXP_NAME = 'grey_radiation_expcutoff_hardened2_t85_3bar_del_flux_0.0'


def main():
  print(f'jax devices: {jax.devices()}', flush=True)

  horizontal = dinosaur.spherical_harmonic.Grid.construct(
      max_wavenumber=MAX_WAVENUMBER, gaussian_nodes=GAUSSIAN_NODES
  )
  vertical = dinosaur.sigma_coordinates.SigmaCoordinates.equidistant_log(
      LAYERS, SCALE_HEIGHTS
  )
  coords = dinosaur.coordinate_systems.CoordinateSystem(
      horizontal=horizontal, vertical=vertical
  )
  physics_specs = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
      radius_si=REDUCED_RADIUS,
      angular_velocity_si=REDUCED_OMEGA,
      gravity_acceleration_si=REDUCED_GRAVITY,
      scale=REDUCED_SCALE,
  )

  state, ref_temps, orography = jgu.initial_state(coords, physics_specs, p0=P0)
  equations = jgu.build_model_equations(
      'grey_radiation', coords, physics_specs, ref_temps, orography, P0
  )

  filter_tau_nondim = physics_specs.nondimensionalize(FILTER_TAU_SI)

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
      filter_type='exponential',
      filter_tau=filter_tau_nondim,
      filter_order=FILTER_ORDER,
      filter_cutoff=FILTER_CUTOFF,
      resume=True,
  )


if __name__ == '__main__':
  main()
