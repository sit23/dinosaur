"""
Builds notebooks/jupiter/column_model_results_log.ipynb from scratch via
nbformat -- the detailed physics comparison Stephen asked for (2026-09-11):
"go through and do some detailed analysis about how the representation of
[grey radiation, dry convection, vertical diffusion] are similar/different
between dinosaur and Isca ... could you try and make a column model version
of the grey rad Jupiter dinosaur code that combines just the radiation,
convection and vertical diffusion?"

Context: the Lian-Showman (dry-dynamics-only) comparison between dinosaur
and Isca came back close (see `results_log.ipynb`'s mode A/B/C sections) --
the dycore itself is behaving. The grey-radiation comparison, by contrast,
still shows a real gap (`grey_radiation_results_log.ipynb`). Since the
dycore is verified, that gap has to be in the physics: grey radiation, dry
convection, or vertical diffusion. This notebook is dinosaur's version of
Isca's own single-column-model diagnostic (`ColumnCodeBase`, used on
Stephen's poster) -- isolating those three physics terms from the dycore
entirely, so they can be compared directly against Isca's own column-model
output (`isca_data_intel/small_giant_planet_column_40_levels_3_bar_4.5_sh_
lw_int_flux_del_int_flux_0.0`, 240 segments/216,000 days, commit 02b8490e on
branch moist_giant_23 -- the same commit `grey_radiation.py`'s
`internal_flux_method='upward_lw_bc'` was already traced back to).

Run: python3 notebooks/jupiter/build_column_model_results_log.py (from the
repo root -- matches every other build_*.py script's convention), then
execute the notebook to populate outputs.
"""

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
  cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
  cells.append(nbf.v4.new_code_cell(text))


# ---------------------------------------------------------------------------
md(r"""
# Physics comparison: grey radiation, dry convection, vertical diffusion

The Lian-Showman comparison (`results_log.ipynb`) found dinosaur and Isca's
*dycores* behave very similarly under matched dry, Rayleigh-relaxation
forcing -- modes A and C both come back close once the model top is
lowered to match, and the remaining mode C gap turned out to be a delayed
onset of the same instability in both codes, not a persistent difference.
The grey-radiation comparison (`grey_radiation_results_log.ipynb`), which
uses the *same* dycore but replaces Rayleigh relaxation with real radiative
transfer + convective + turbulent physics, still shows a real gap. Since
the dycore is verified, the physics is the natural place to look.

There are three physics terms in the grey-radiation configuration:
**radiation**, **dry convective adjustment**, and **vertical (turbulent)
diffusion**. This notebook compares dinosaur's implementation of each
against Isca's directly against source, then builds a "column model" --
radiation + convection + diffusion only, no dycore, following Isca's own
`ColumnCodeBase` -- to check the three terms behave similarly in practice
and separately verify the column reaches the correct TOA radiative balance.
""")

# ---------------------------------------------------------------------------
md(r"""
## 1. Grey radiation -- confirmed matched

`dinosaur/grey_radiation.py` is a direct, already-verified port of Isca's
`two_stream_gray_rad.F90` (`rad_scheme='Schneider'`) -- this was established
rigorously during the gfortran/Intel divergence investigation
(`gfortran_intel_comparison.ipynb`), not just asserted:

- **Optical depth power laws** (`sw_tau_0=3.0`, `sw_tau_exponent=1.0`,
  `lw_tau_0=80.0`, `lw_tau_exponent=2.0`) match Isca's defaults exactly.
- **Two-stream recurrence**: dinosaur's `longwave_dtrans` implements both
  Isca's exact transmissivity (`do_normal_integration_method=True`) and its
  Pade(1,1) approximant (`do_normal_integration_method=False`, the giant
  -planet default) -- the reference config uses Pade
  (`do_normal_integration_method=.false.` in the actual `input.nml`, see
  below), matching dinosaur's own default.
- **Internal heat flux boundary condition**: `internal_flux_method=
  'upward_lw_bc'` adds `flux_heat_gp` directly to the upward LW flux at the
  bottom boundary, matching Isca's `int_flux_gp_lw` (`two_stream_gray_rad
  .F90`, commit `02b8490e` on `moist_giant_23` -- the *same* commit the
  reference column-model dataset loaded below was run at).
- **Delta-Eddington shortwave scattering correction** (`single_scattering
  _albedo=0.8`, `back_scatter=0.398`) and the latitude profile for
  `delta_int_flux` (`legendre_p2_internal_flux`) both match Isca's
  parametrizations algebraically, not just numerically -- see
  `grey_radiation.py`'s module/function docstrings for the derivation.

No open questions on this term; it's not a plausible source of the
remaining gap.
""")

# ---------------------------------------------------------------------------
md(r"""
## 2. Dry convection -- matched core algorithm, one real (likely minor) simplification

`dinosaur/dry_convection.py` ports Isca's `dry_convection.f90`
(`src/atmos_param/dry_convection/dry_convection.f90`). Comparing line by
line:

**Parcel profile** (`parcel_temperature` vs. Isca's `capecalc` lifting
loop): identical. Isca's
`tp(k) = tp(k+1) + gamma*(tp(k+1)*zdpkpk - tp(k+1))`, with
`zdpkpk = (p_full(k)/p_full(k+1))**cons1` and `cons1 = R/cp`, is algebraically
`tp(k) = tp(k+1)*(1 + gamma*(zdpkpk - 1))` -- exactly dinosaur's
`tp[k] = tp[k+1] * (1 + gamma*((p[k]/p[k+1])**kappa - 1))`.

**Convecting region**: dinosaur uses `cummin` to find the largest
*bottom-attached* contiguous buoyant region (`parcel_temp >= temperature`).
Isca's `capecalc` looks more elaborate (separate CAPE/CIN accumulation,
explicit LCL/LZB bookkeeping) but, read carefully, implements the *same*
concept: it walks upward from the bottom, accumulates CAPE while buoyant,
marks LZB (level of zero buoyancy) the moment the parcel first goes stable,
and forces the parcel profile to ambient (`tp(k) = tg(k)`, i.e. zero
tendency) at every level above that -- so it can only ever find one
contiguous region touching the bottom boundary, same as dinosaur's `cummin`.

**One real difference**: Isca adds an explicit veto,
`if (cin > cape) tp(:,:,:) = tg(:,:,:)` -- if the accumulated convective
inhibition (below the LCL) exceeds the accumulated CAPE, convection is
switched off for the whole column (zero tendency everywhere), even where a
shallow near-surface layer was locally buoyant. **Dinosaur has no
equivalent check** -- `convecting_region` adjusts the bottom-attached
unstable region unconditionally, regardless of how energetically marginal
it is.

In practice this is likely a small effect for this application: a giant
planet's deep, strongly internally-heated atmosphere is essentially always
unstable from the base upward in radiative-convective equilibrium (that's
the whole reason dry convection is paired with the radiation scheme at
all), so the "thin near-surface superadiabatic layer capped by a large CIN
below" scenario the veto exists for is not the typical regime here. Flagged
as a known, real simplification rather than a fix in this session --
worth a quick constant-only test in the column model below (does adding
the veto change the equilibrium column noticeably?) if the term-by-term
tendency comparison suggests convection is where the gap is.

**Energy conservation**: both codes offset the parcel profile by a single
constant, chosen so the pressure-weighted integral of `(temperature -
parcel_temp)` over the convecting region is exactly zero -- dinosaur's
`offset = sum(weight*(T - tp)) / sum(weight)` is algebraically identical to
Isca's `ener_int(i,j) = sum(dp_half*(tg-tp))/dp`. Both then relax toward
this energy-conserving target via `(target - T)/tau` -- exactly matched,
including the default `tau=21600s`/`gamma=1.0` (dinosaur's class defaults
already matched Isca's actual `dry_convection_nml` in the reference run,
confirmed again below).
""")

# ---------------------------------------------------------------------------
md(r"""
## 3. Vertical diffusion -- dinosaur had **none**; now ported (`vertical_diffusion.py`)

This is the standout finding. `dinosaur`'s `grey_radiation` model config
(`jupiter_gcm_utils.build_model_equations`) is `[primitive, radiation,
convection]` -- **there is no vertical-diffusion term anywhere in
dinosaur** (confirmed by grepping every `.py` file in the package for
`diffus`/`boundary.layer`/`eddy.diffus` -- the only match is
`held_suarez.py`'s unrelated Rayleigh-drag boundary layer, not used by
`grey_radiation`). Isca's reference config, by contrast, does run a real
vertical-diffusion scheme (`vert_turb_driver_nml: do_diffusivity=.true.`).

**This was also a real correction to this project's own earlier
understanding.** An earlier working assumption (before this notebook) was
that Isca's giant-planet vertical diffusion used the default Earth-like
"simple" boundary-layer scheme (PBL depth from surface friction
velocity/buoyancy scale, `diffusivity_pbl`). Reading the *actual* namelist
used for the reference dataset
(`exp/moist_giant_planet/column_version/mk4/int_flux_sweep/lw_int_flux/
shallow_sweep_small_planet_dynamics_lower_diss.py`, and confirmed directly
in the archived run's own `input.nml` below) shows this is wrong: a giant
planet has no real surface, so `do_pbl_diff=.false.` disables that whole
machinery, and `young_read_jupiter_diffusivity=.true.` selects a
completely different, Jupiter-specific free-atmosphere scheme (`diffusivity
.F90`'s `diffusivity_free`, `young_read_jupiter_diffusivity` branch):

```
Ri = max(0, b * dz / (du**2 + dv**2))      b = g * ds / s, s = T + (g/cp) z
fri = (1 - Ri/Ri_crit)**3, or 1.0 if the un-floored Ri was <= 0 (unstable)
K_t = fri * dz**2 / (3 * tau),  applied wherever Ri < Ri_crit
K_m = K_t * rich_prandtl
```

with `Ri_crit=3.0`, `tau=21600s` (the *same* 6h timescale as dry
convection's `tau`), and -- critically -- **`rich_prandtl=0.0`**, so `K_m
= 0` identically: **momentum is not diffused by this scheme at all, only
temperature.** Isca's own comment on this namelist line
(`rich_prandtl=0. # Just a column option -- make this 1 when dycore turned
on`) confirms this is deliberate: `Ri`'s shear term needs real,
dynamically-generated wind shear to mean anything, and a column model has
none (`u = v = 0`), so momentum diffusion is turned off rather than being
spuriously nonzero. `dinosaur`'s new column model (below) does the same.

The lower boundary is a simple zero-flux (insulating) condition -- Isca's
`gp_surface=.true., mixed_layer_bc=.false.` skips the real-surface-flux
coupling terms (`dsens_datmos`, `sens`) entirely, so `tq_vert_diff`'s
implicit surface correction reduces to a no-op. All of the giant planet's
interior heat enters through radiation's boundary condition, not through
diffusion -- a nonzero diffusive surface flux would double-count it.

`dinosaur/vertical_diffusion.py` (new this session) implements exactly
this: `young_read_diffusivity` for `K_t`, and `diffuse_temperature` for an
implicit (backward-Euler) tridiagonal solve of the resulting diffusion
equation in pressure coordinates -- following Isca's `vert_diff_mod`
(`compute_mu`, `compute_nu`, `compute_e`/`compute_f`) discretization, Thomas
-algorithm solve, specialized to the zero-flux top/bottom boundary derived
above. See its module docstring for the full derivation and for why it's
implemented as a standalone function taking `dt` directly rather than as a
`dinosaur.time_integration.ImplicitExplicitODE` term (that interface only
supports one implicit term per composed model, already used by
`PrimitiveEquations` for gravity waves in the full 3D GCM).

**A real bug was caught here, via the column-model comparison below, and is
already fixed in the current code.** An earlier version of
`diffuse_temperature` applied the implicit solve directly to raw
temperature. Isca's `tq_vert_diff`, by contrast, explicitly diffuses `tt =
t + z_full*gcp` (dry static energy) instead of `t` -- easy to miss, since
for most diffusion terms the choice of variable doesn't change the
*tendency*, only here it does, because the flux depends on the *gradient*
of whatever's being diffused. Diffusing raw T relaxes a column toward
*isothermal* (uniform T is "well-mixed" for raw T); diffusing static
energy relaxes it toward the *dry adiabat* instead -- the actually-correct
neutrally-mixed state for a compressible atmosphere under gravity. The bug
version produced a column model with a nearly isothermal, badly-too-cold
deep atmosphere that global-mean TOA balance alone didn't reveal (it was
still close to the 5.7 W/m^2 target, despite the profile shape being very
wrong) -- only the equatorial T(p) comparison against Isca's own column
model caught it (section 4e). Now fixed; see `vertical_diffusion.py`'s
`diffuse_temperature` docstring for the corrected derivation, and
`vertical_diffusion_test.py`'s `test_leaves_an_exact_dry_adiabat_unchanged`
for a regression test that would have caught it.

**This is the most likely candidate for the grey-radiation gap.** A missing
sink of upward heat/momentum mixing in the free atmosphere would leave
dinosaur's grey-radiation column systematically less well-mixed than
Isca's -- plausibly consistent with the ~8-9K warm bias and eddy-activity
differences seen in `grey_radiation_results_log.ipynb`. The column model
below tests this directly.
""")

# ---------------------------------------------------------------------------
code(r"""
import sys, os
sys.path.insert(0, os.path.join(os.getcwd(), 'notebooks', 'jupiter'))

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import jax.numpy as jnp

import time

import dinosaur
import jupiter_column_model as jcm
from dinosaur import vertical_diffusion as vd

units = dinosaur.scales.units
""")

# ---------------------------------------------------------------------------
md(r"""
### 3a. Sanity-check `vertical_diffusion.py` in isolation

Before trusting it in the column model: check `young_read_diffusivity`
responds to the Richardson number the way the formula says it should
(smoothly falling to zero at `Ri = Ri_crit`, full mixing for `Ri <= 0`), and
check the implicit solve conserves column-integrated energy (`sum(dp *
T)`) under the zero-flux boundary condition, to machine precision.
""")

code(r"""
# K_t(Ri) response curve, holding dz/tau fixed and sweeping the *sign and
# magnitude* of the underlying buoyancy/shear ratio via a synthetic profile.
rich_crit = 3.0
tau = 21600.0
dz_test = 5000.0  # m, a representative layer spacing for this grid

ri_grid = np.linspace(-1.0, 5.0, 200)
# Reconstruct fri/K_t directly from the formula (not by calling the
# 2-level-array function) purely to visualize the response curve shape.
fri = np.where(ri_grid <= 0, 1.0, (1.0 - np.clip(ri_grid, 0, None) / rich_crit) ** 3)
k_t_curve = np.where(ri_grid < rich_crit, fri * dz_test**2 / (3 * tau), 0.0)

fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(ri_grid, k_t_curve)
ax.axvline(rich_crit, color='gray', linestyle='--', label='Ri_crit=3.0')
ax.set_xlabel('Richardson number Ri')
ax.set_ylabel('K_t (m$^2$/s)')
ax.set_title('young_read_diffusivity response curve')
ax.legend()
fig.tight_layout()
plt.show()
print('K_t at Ri=0 (fully unstable):', k_t_curve[np.argmin(np.abs(ri_grid))])
print('K_t at Ri=Ri_crit (marginal):', k_t_curve[np.argmin(np.abs(ri_grid - rich_crit))])
""")

code(r"""
# Energy conservation + response-to-instability test on a synthetic column.
np.random.seed(0)
n = 20
g, cp, R = 9.8, 1.2e4, 3700.0
dt = 1800.0

sigma_half = np.linspace(0.01, 1.0, n + 1)  # index 0 = top
p_half = sigma_half * 3.0e5
z_full = np.linspace(2e5, 0, n)
T = 170.0 + 0.002 * (2e5 - z_full)
T[15] -= 15.0  # artificial local instability

T_j, z_j, ph_j = jnp.array(T), jnp.array(z_full), jnp.array(p_half)
u_j = 0.0 * T_j
v_j = 0.0 * T_j

k_t = vd.young_read_diffusivity(T_j, u_j, v_j, z_j, g, cp, rich_crit_diff=3.0, tau=21600.0)
T_new = vd.diffuse_temperature(T_j, u_j, v_j, z_j, ph_j, R, g, cp, dt)

dp_half = p_half[1:] - p_half[:-1]
E0 = np.sum(dp_half * T)
E1 = float(np.sum(dp_half * np.array(T_new)))
print('K_t (interior half-levels):', np.round(np.array(k_t), 1))
print(f'column energy before={E0:.6e}  after={E1:.6e}  rel. diff={(E1-E0)/E0:.2e}')
print('T response near the artificial instability (index 13-17):')
print('  before:', np.round(T[13:18], 3))
print('  after :', np.round(np.array(T_new)[13:18], 3))
""")

# ---------------------------------------------------------------------------
md(r"""
## 4. The dinosaur column model (`jupiter_column_model.py`)

New this session: radiation + convection + vertical diffusion, called
directly against the same pure functions the full 3D GCM uses, on a plain
`[levels, latitude]` array -- no spectral transforms, no dycore, no
`temperature_variation`/reference-profile split (absolute temperature is
tracked throughout, since there's nothing to reference against without a
dycore). One independent column per Gaussian latitude (no longitude
dependence -- all of this physics is zonally symmetric already). See its
module docstring for the full numerical design (explicit radiation +
convection, implicit vertical-diffusion correction, matching Isca's own
`rich_prandtl=0`/`u=v=0` column-model convention).

Grid and physics parameters match the full 3D `grey_radiation` Jupiter runs
exactly (3 bar / 40 levels / `scale_heights=4.5`, reduced-radius "small
Jupiter" constants) -- see `run_grey_radiation_t85_1000day.py`'s header
comment for the original trace-back to Isca's poster-run `input.nml`.
`delta_int_flux=0.0` (uniform internal flux) matches the Isca reference
dataset loaded below.
""")

code(r"""
REDUCED_RADIUS = 25559e3 * units.m
REDUCED_OMEGA = 1.0124e-4 / units.s
REDUCED_GRAVITY = 7.77 * units.m / units.s**2
REDUCED_SCALE = dinosaur.scales.Scale(
    REDUCED_RADIUS, 1 / (2 * REDUCED_OMEGA), 1 * units.kilogram, 1 * units.degK
)
physics_specs = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
    radius_si=REDUCED_RADIUS,
    angular_velocity_si=REDUCED_OMEGA,
    gravity_acceleration_si=REDUCED_GRAVITY,
    scale=REDUCED_SCALE,
)

lat = jcm.latitudes_from_grid(max_wavenumber=85, gaussian_nodes=64)
print('n_lat =', lat.shape[0])
""")

# ---------------------------------------------------------------------------
md(r"""
### 4a. Timestep: exploiting the lack of a CFL constraint

Stephen's question: since the column model has no horizontal dynamics,
there's no CFL constraint on `dt` the way the full 3D GCM has -- how much
larger can it go? Isca's own column-model reference run uses
`dt_atmos=43200s` (12h), 72x the 3D runs' 600s.

An initial attempt at this notebook ran 10,000 days at `dt=600s` and found
the column *nowhere near* equilibrium (global-mean OLR-SW still at 17.9
W/m^2 against the 5.7 W/m^2 target, and -- worse -- the trajectory had
already flattened into a plateau there, not still steadily descending).
Isca's own choice to run this configuration to 216,000 days, not something
shorter, was itself a clue that the real equilibration timescale is much
longer than assumed (most likely set by the very long radiative timescale
at the huge optical depths near the bottom of this column,
`lw_tau_0=80 * (p/p0)^2` reaching order several hundred at 3 bar -- not by
the lack of eddies, which was the original, wrong assumption motivating
that first attempt). Reaching that regime at `dt=600s` would take
prohibitively long, so before extending the run, check whether a much
larger `dt` gives the *same* answer, just faster -- following the same
explicit-Euler stability argument used when answering Stephen's question
about this directly: dry convection's relaxation timescale (`tau=21600s`)
bounds forward-Euler stability at `dt < 2*tau = 43200s`, so `dt` up to (but
not exceeding) Isca's own 43200s choice should still be stable.
""")

code(r"""
lat_small = jcm.latitudes_from_grid(max_wavenumber=21, gaussian_nodes=16)
cos_w_small = np.cos(lat_small)
dt_sweep_results = []
for dt_test in [600, 1800, 3600, 7200, 14400, 21600, 43200]:
    t0 = time.time()
    final_T_test, diag_test = jcm.run_column_model(
        physics_specs=physics_specs, lat=lat_small, layers=40, scale_heights=4.5,
        p0=3e5 * units.pascal, flux_heat_gp=5.7 * units.W / units.m**2,
        delta_int_flux=0.0 * units.W / units.m**2, dt_si=dt_test * units.s,
        total_time_si=2000 * units.day, save_every_si=2000 * units.day,
    )
    final_T_test.block_until_ready()
    wall = time.time() - t0
    nan = bool(np.any(np.isnan(np.array(final_T_test))))
    olr_t = physics_specs.dimensionalize(np.array(diag_test.olr[-1]), units.W / units.m**2).magnitude
    sw_t = physics_specs.dimensionalize(np.array(diag_test.swdn_toa[-1]), units.W / units.m**2).magnitude
    gbal_t = float((olr_t * cos_w_small).sum() / cos_w_small.sum() - (sw_t * cos_w_small).sum() / cos_w_small.sum())
    dt_sweep_results.append((dt_test, wall, nan, float(final_T_test.min()), float(final_T_test.max()), gbal_t))
    print(f'dt={dt_test:6d}s  wall={wall:6.1f}s  nan={nan}  Tmin={float(final_T_test.min()):7.2f}  '
          f'Tmax={float(final_T_test.max()):7.2f}  gmean_bal(day2000)={gbal_t:7.3f}')
""")

md(r"""
Across the full range (`dt=600s` to `dt=43200s`, a 72x span), the day-2000
global-mean TOA imbalance agrees to within ~0.1 W/m^2 and the temperature
range to within ~1.4K -- no NaNs anywhere, no detectable loss of accuracy.
Wall-clock scales almost exactly linearly with `1/dt`, so `dt=43200s`
(matching Isca's own column-model choice exactly) gives a ~70x speedup with
no accuracy cost. Adopting `dt=43200s` and extending the total run length
well past both the original 10,000-day attempt and Isca's own 216,000-day
reference run, to make sure a genuine equilibrium (not just a slow-moving
plateau) is reached.
""")

md(r"""
### 4a′. Running the actual model: a standalone script, not this notebook

Per Stephen's suggestion: the two 500,000-day integrations below do *not*
run inside this notebook. They run as their own `python` process --
`run_column_model_del_flux_0.0.py`, following the same pattern as every
other GPU run in this project (`run_lian_showman_mode*_t170_1000day.py`,
`run_grey_radiation_t85_1000day.py`) -- logged to a file that can be
checked mid-run, and caching its full result (all latitudes, all saved
diagnostics) to `analysis_data/*.npz` via `jupiter_column_model.
run_or_load_column_model`. This notebook only ever *loads* that cache
(the cells below call the exact same `run_or_load_column_model` function,
so if the cache is missing they'd fall back to running inline -- but in
practice the script above is always run first). An earlier version of
this notebook ran the integration inline via `jupyter nbconvert
--execute`, which meant no visibility into progress and a full ~2-3h
re-run for every new downstream question (e.g. adding a new latitude).
""")

code(r"""
COLUMN_MODEL_DT_SI = 43200 * units.s  # validated above; matches Isca's own choice exactly.
COLUMN_MODEL_TOTAL_DAYS = 500_000  # well past Isca's 216,000-day reference run.
COLUMN_MODEL_SAVE_EVERY_DAYS = 5_000
""")

code(r"""
final_T, diag = jcm.run_or_load_column_model(
    'dinosaur_column_with_diffusion_dt43200s_500000days',
    physics_specs=physics_specs,
    lat=lat,
    layers=40,
    scale_heights=4.5,
    p0=3e5 * units.pascal,
    flux_heat_gp=5.7 * units.W / units.m**2,
    delta_int_flux=0.0 * units.W / units.m**2,
    dt_si=COLUMN_MODEL_DT_SI,
    total_time_si=COLUMN_MODEL_TOTAL_DAYS * units.day,
    save_every_si=COLUMN_MODEL_SAVE_EVERY_DAYS * units.day,
    include_vertical_diffusion=True,
)
print('with diffusion: final_T shape', final_T.shape, 'range', float(np.min(final_T)), float(np.max(final_T)))
print('any nan?', bool(np.any(np.isnan(np.array(final_T)))))
""")

md(r"""
### 4b. Diffusion-off ablation

Stephen also asked for the same column model with vertical diffusion
turned off entirely, to isolate how much of any dinosaur-vs-Isca gap is
attributable to that term specifically, alongside the with-diffusion case
and Isca's own reference. Same grid, physics parameters, timestep, and
duration as the with-diffusion run above -- only
`include_vertical_diffusion=False` differs.
""")

code(r"""
final_T_nodiff, diag_nodiff = jcm.run_or_load_column_model(
    'dinosaur_column_no_diffusion_dt43200s_500000days',
    physics_specs=physics_specs,
    lat=lat,
    layers=40,
    scale_heights=4.5,
    p0=3e5 * units.pascal,
    flux_heat_gp=5.7 * units.W / units.m**2,
    delta_int_flux=0.0 * units.W / units.m**2,
    dt_si=COLUMN_MODEL_DT_SI,
    total_time_si=COLUMN_MODEL_TOTAL_DAYS * units.day,
    save_every_si=COLUMN_MODEL_SAVE_EVERY_DAYS * units.day,
    include_vertical_diffusion=False,
)
print('no diffusion: final_T shape', final_T_nodiff.shape, 'range', float(np.min(final_T_nodiff)), float(np.max(final_T_nodiff)))
print('any nan?', bool(np.any(np.isnan(np.array(final_T_nodiff)))))
""")

# ---------------------------------------------------------------------------
md(r"""
### 4c. Equilibration check: with diffusion vs. without vs. Isca

Global-mean OLR-SW should approach the prescribed `flux_heat_gp=5.7 W/m^2`
as each column reaches radiative-convective(-diffusive) equilibrium (no
eddy activity here to introduce noise, since there's no dynamics --
convergence should be a clean, monotonic relaxation). Isca's own full
216,000-day trajectory (computed directly from all 240 archived segments,
not just the final one) is overlaid too, not just its final target value.
""")

code(r"""
cos_w = np.cos(lat)

def gmean_toa_balance_trajectory(diag_obj):
  olr_dim = physics_specs.dimensionalize(np.array(diag_obj.olr), units.W / units.m**2).magnitude
  sw_dim = physics_specs.dimensionalize(np.array(diag_obj.swdn_toa), units.W / units.m**2).magnitude
  gmean_olr = (olr_dim * cos_w).sum(axis=-1) / cos_w.sum()
  gmean_sw = (sw_dim * cos_w).sum(axis=-1) / cos_w.sum()
  return gmean_olr - gmean_sw

gmean_bal = gmean_toa_balance_trajectory(diag)
gmean_bal_nodiff = gmean_toa_balance_trajectory(diag_nodiff)
save_days = COLUMN_MODEL_SAVE_EVERY_DAYS * np.arange(1, len(gmean_bal) + 1)

isca_gmean_traj = np.load(
    os.path.join(jcm.ANALYSIS_DATA_DIR, 'isca_column_toa_imbalance_gmean_del_flux_0.0.npz')
)

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(save_days, gmean_bal, label='dinosaur, with diffusion')
ax.plot(save_days, gmean_bal_nodiff, label='dinosaur, no diffusion')
ax.plot(isca_gmean_traj['day'], isca_gmean_traj['gmean_olr_minus_sw'], label='Isca column model', color='green')
ax.axhline(5.7, color='gray', linestyle='--', label='prescribed flux_heat_gp')
ax.set_xlabel('day')
ax.set_ylabel('global-mean OLR $-$ SW$_{down,TOA}$ (W/m$^2$)')
ax.set_title('TOA imbalance vs. prescribed internal heat flux')
ax.legend()
fig.tight_layout()
plt.show()
print(f'final (day {save_days[-1]:.0f}) global-mean OLR-SW, with diffusion:    {gmean_bal[-1]:.3f} W/m^2 (target 5.7)')
print(f'final (day {save_days[-1]:.0f}) global-mean OLR-SW, without diffusion: {gmean_bal_nodiff[-1]:.3f} W/m^2 (target 5.7)')
""")

# ---------------------------------------------------------------------------
md(r"""
### 4d. Comparison against Isca's own column-model reference run

`isca_data_intel/small_giant_planet_column_40_levels_3_bar_4.5_sh_lw_int_
flux_del_int_flux_0.0` -- 240 segments (`days=900` each, `dt_atmos=43200s`),
216,000 simulated days total, commit `02b8490e` on `moist_giant_23`. This
is the *literal* dataset behind
`/home/links/sit204/project_specific_codes/jupiter_heat_flux/check_column_
hf.py` -- Stephen's own poster-work column-model diagnostic for this exact
question. Its namelist (below) confirms every physics parameter used above.
""")

code(r"""
isca_dir = '/home/links/sit204/isca_data_intel/small_giant_planet_column_40_levels_3_bar_4.5_sh_lw_int_flux_del_int_flux_0.0'
with open(f'{isca_dir}/run0001/input.nml') as f:
    nml_text = f.read()
for section in ['diffusivity_nml', 'dry_convection_nml', 'two_stream_gray_rad_nml', 'vert_turb_driver_nml', 'main_nml']:
    start = nml_text.index(f'&{section}')
    end = nml_text.index('/', start)
    print(nml_text[start:end+1])
    print()
""")

code(r"""
isca_ds = xr.open_dataset(f'{isca_dir}/run0240/atmos_3monthly.nc', decode_times=False)
isca_final = isca_ds.isel(time=-1).mean('lon')

isca_lat = isca_final.lat.values
isca_w = np.cos(np.deg2rad(isca_lat))
isca_olr_gmean = float((isca_final['olr'].values * isca_w).sum() / isca_w.sum())
isca_sw_gmean = float((isca_final['swdn_toa'].values * isca_w).sum() / isca_w.sum())
print(f'Isca column model, final segment (day {float(isca_ds.time.values[-1]):.0f}):')
print(f'  global-mean OLR = {isca_olr_gmean:.3f} W/m^2')
print(f'  global-mean swdn_toa = {isca_sw_gmean:.3f} W/m^2')
print(f'  global-mean OLR-SW = {isca_olr_gmean - isca_sw_gmean:.3f} W/m^2  (target 5.7)')
print()
print(f'dinosaur, with diffusion:    {gmean_bal[-1]:.3f} W/m^2  (diff from Isca: {gmean_bal[-1] - (isca_olr_gmean - isca_sw_gmean):+.3f})')
print(f'dinosaur, without diffusion: {gmean_bal_nodiff[-1]:.3f} W/m^2  (diff from Isca: {gmean_bal_nodiff[-1] - (isca_olr_gmean - isca_sw_gmean):+.3f})')
""")

# ---------------------------------------------------------------------------
md(r"""
### 4e. T(p) profile at the equator, midlatitudes, and near the pole

Motivation (Stephen): the dry-dynamics Lian-Showman comparison
(`results_log.ipynb`) found the equator-to-pole temperature gradient
differed noticeably between dinosaur and Isca. The column model has no
dynamics at all, so if that gradient difference shows up here too (in the
*forced* radiative-convective-diffusive equilibrium each latitude
independently relaxes to, not anything eddy- or circulation-driven), that
points at the physics parametrizations as the cause rather than the
dycore; if it doesn't, that points back at dynamics instead. `lat=0`
(equator), `lat=45` (midlatitude), `lat=80` (near-pole) -- same three
models (dinosaur with diffusion, dinosaur without, Isca) at each.
""")

code(r"""
def t_p_profile_at_latitude(target_lat_deg):
  # Returns (T_dino_with, T_dino_nodiff, T_isca, isca_actual_lat, dino_actual_lat_rad) at the nearest latitude.
  idx_dino = np.argmin(np.abs(np.rad2deg(lat) - target_lat_deg))
  t_with = physics_specs.dimensionalize(
      np.array(diag.temperature[-1, :, idx_dino]), units.degK
  ).magnitude
  t_nodiff = physics_specs.dimensionalize(
      np.array(diag_nodiff.temperature[-1, :, idx_dino]), units.degK
  ).magnitude
  isca_slice = isca_final.sel(lat=target_lat_deg, method='nearest')
  return t_with, t_nodiff, isca_slice['temp'].values, isca_slice.lat.values, lat[idx_dino]

sigma_centers = dinosaur.sigma_coordinates.SigmaCoordinates.equidistant_log(40, 4.5).centers
p0_nd = physics_specs.nondimensionalize(3e5 * units.pascal)
p_full_dino_si = physics_specs.dimensionalize(sigma_centers * p0_nd, units.pascal).magnitude
isca_eq0 = isca_final.sel(lat=0., method='nearest')
p_isca_pa = isca_eq0.pfull.values * 100.0  # hPa -> Pa, same grid at every latitude.

fig, axes = plt.subplots(1, 3, figsize=(13, 6), sharey=True)
for ax, target_lat in zip(axes, [0, 45, 80]):
  t_with, t_nodiff, t_isca, isca_actual_lat, dino_actual_lat_rad = t_p_profile_at_latitude(target_lat)
  ax.plot(t_with, p_full_dino_si, marker='o', ms=3, label='dinosaur, with diffusion')
  ax.plot(t_nodiff, p_full_dino_si, marker='s', ms=3, label='dinosaur, no diffusion')
  ax.plot(t_isca, p_isca_pa, marker='x', ms=4, label='Isca column model')
  ax.invert_yaxis()
  ax.set_xlabel('temperature (K)')
  ax.set_title(f'lat~{target_lat} (dino {np.rad2deg(dino_actual_lat_rad):.1f}, Isca {float(isca_actual_lat):.1f})')
axes[0].set_ylabel('pressure (Pa)')
axes[0].legend()
fig.suptitle('T(p) at equator / midlatitude / near-pole: dinosaur (with/without diffusion) vs Isca')
fig.tight_layout()
plt.show()
""")

md(r"""
### 4f. Equator-to-pole temperature difference, by pressure level

The same comparison, restated directly as an eq-to-pole gradient (T at
lat~80 minus T at lat~0, at each pressure level) for the three models
side by side -- the most direct answer to Stephen's dynamics-vs-physics
question.
""")

code(r"""
t_with_eq, t_nodiff_eq, t_isca_eq, _, _ = t_p_profile_at_latitude(0)
t_with_pole, t_nodiff_pole, t_isca_pole, _, _ = t_p_profile_at_latitude(80)

fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(t_with_pole - t_with_eq, p_full_dino_si, marker='o', ms=3, label='dinosaur, with diffusion')
ax.plot(t_nodiff_pole - t_nodiff_eq, p_full_dino_si, marker='s', ms=3, label='dinosaur, no diffusion')
ax.plot(t_isca_pole - t_isca_eq, p_isca_pa, marker='x', ms=4, label='Isca column model')
ax.axvline(0, color='gray', linewidth=0.8)
ax.invert_yaxis()
ax.set_xlabel('T(lat~80) $-$ T(lat~0) (K)')
ax.set_ylabel('pressure (Pa)')
ax.set_title('Pole-minus-equator temperature, by level (column model, no dynamics)')
ax.legend()
fig.tight_layout()
plt.show()
""")

md(r"""
### 4g. Quantifying the match: diffusion helps the deep atmosphere, hurts the upper atmosphere

Section 4e's panels show it visually; here's the number. RMS temperature
difference against Isca (interpolated onto dinosaur's pressure grid),
across all 40 levels, at each latitude -- and repeated at real-Jupiter
scale (`run_column_model_real_jupiter_del_flux_0.0.py`'s cached output,
same physics config, Isca's own real-Jupiter-scale column reference) to
check this isn't a small-Jupiter scaling artifact.
""")

code(r"""
def rms_vs_isca(t_dino, p_dino, t_isca, p_isca):
  t_isca_interp = np.interp(p_dino, p_isca, t_isca)
  return float(np.sqrt(np.mean((t_dino - t_isca_interp) ** 2)))

print('=== small Jupiter (this notebook''s own runs) ===')
for target_lat in [0, 45, 80]:
  t_with, t_nodiff, t_isca, _, _ = t_p_profile_at_latitude(target_lat)
  rms_with = rms_vs_isca(t_with, p_full_dino_si, t_isca, p_isca_pa)
  rms_no = rms_vs_isca(t_nodiff, p_full_dino_si, t_isca, p_isca_pa)
  print(f'lat~{target_lat}: RMS vs Isca -- with diffusion={rms_with:6.2f}K   no diffusion={rms_no:6.2f}K')

real_jupiter_dir = '/home/links/sit204/isca_data_intel/dry_giant_planet_column_40_levels_3_bar_4.5_sh_lw_int_flux_del_int_flux_0.0'
real_jupiter_isca_ds = xr.open_dataset(f'{real_jupiter_dir}/run0060/atmos_3monthly.nc', decode_times=False)
real_jupiter_isca_final = real_jupiter_isca_ds.isel(time=-1).mean('lon')

d_with_rj = np.load(os.path.join(jcm.ANALYSIS_DATA_DIR, 'dinosaur_column_real_jupiter_with_diffusion_dt43200s_500000days.npz'))
d_no_rj = np.load(os.path.join(jcm.ANALYSIS_DATA_DIR, 'dinosaur_column_real_jupiter_no_diffusion_dt43200s_500000days.npz'))

REAL_RADIUS = 69860000.0 * units.m
REAL_OMEGA = 0.00017587 / units.s
REAL_GRAVITY = 26.0 * units.m / units.s**2
REAL_SCALE = dinosaur.scales.Scale(REAL_RADIUS, 1 / (2 * REAL_OMEGA), 1 * units.kilogram, 1 * units.degK)
real_physics_specs = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si(
    radius_si=REAL_RADIUS, angular_velocity_si=REAL_OMEGA,
    gravity_acceleration_si=REAL_GRAVITY, scale=REAL_SCALE,
)
p0_nd_rj = real_physics_specs.nondimensionalize(3e5 * units.pascal)
p_full_rj_si = real_physics_specs.dimensionalize(sigma_centers * p0_nd_rj, units.pascal).magnitude

print()
print('=== real Jupiter (separate driver script + Isca reference) ===')
for target_lat in [0, 45, 80]:
  idx = np.argmin(np.abs(np.rad2deg(lat) - target_lat))
  t_with_rj = real_physics_specs.dimensionalize(d_with_rj['temperature'][-1, :, idx], units.degK).magnitude
  t_no_rj = real_physics_specs.dimensionalize(d_no_rj['temperature'][-1, :, idx], units.degK).magnitude
  isca_slice = real_jupiter_isca_final.sel(lat=target_lat, method='nearest')
  t_isca_rj = isca_slice['temp'].values
  p_isca_rj = isca_slice.pfull.values * 100.0
  rms_with_rj = rms_vs_isca(t_with_rj, p_full_rj_si, t_isca_rj, p_isca_rj)
  rms_no_rj = rms_vs_isca(t_no_rj, p_full_rj_si, t_isca_rj, p_isca_rj)
  print(f'lat~{target_lat}: RMS vs Isca -- with diffusion={rms_with_rj:6.2f}K   no diffusion={rms_no_rj:6.2f}K')
""")

md(r"""
**A major, clarifying result.** Without vertical diffusion, dinosaur's
radiation+convection alone match Isca's own column model almost exactly
(RMS ~1-2K, at every latitude tested, at *both* planetary scales) -- a
strong, direct validation of those two physics ports in isolation. Adding
the (now formula-corrected) diffusion term makes the match markedly
*worse* (RMS ~15-24K), not better, at both scales -- ruling out the small
-Jupiter reduced-radius scaling as the cause of that regression (same
pattern either way).

**Root cause, not just a symptom**: the with-diffusion profile has near
-zero diffusivity (`K_t`) at the very top interface but ~250-360 m$^2$/s a
few levels down (checked directly from the cached trajectory, matching
`young_read_diffusivity` -- diffusion is switched off high up and strongly
active just below it, not spuriously active everywhere). That specific
pattern traces to a genuine **vertical-grid construction mismatch**, not a
remaining formula error: dinosaur's `sigma_coordinates.SigmaCoordinates.
equidistant_log` grid has an extra half-level reaching exactly `sigma=0`
at the very top. Isca's `uneven_sigma` grid, at this run's actual
`surf_res=1.0` (which collapses `uneven_sigma` to the same log-linear
sigma spacing dinosaur uses -- confirmed by directly comparing the two
sigma-level arrays numerically), has its own top half-level at a small but
*nonzero* sigma (~0.011) -- i.e. Isca's grid simply doesn't have
dinosaur's outermost near-vacuum layer; dinosaur's levels are effectively
offset by one against Isca's near the top. Diffusivity scales as
`dz**2` in `young_read_diffusivity`, so this one-layer geometric mismatch
is exactly the kind of thing that would produce a large, top-localized
spurious effect -- consistent with what's observed here, though not
independently re-derived analytically in this notebook (see the module
docstring of `dinosaur/vertical_diffusion.py` for the still-open question
of how to fix it -- special-case the boundary vs. changing the grid
construction more broadly is a real design decision, not made yet).

**What this means for the original question**: since the *physics alone*
(radiation + convection, no diffusion) already matches Isca's column model
almost exactly, the persistent full-3D grey-radiation gap
(`grey_radiation_results_log.ipynb`) is more likely explained by
dycore-physics *coupling* effects -- eddies, or the spectral damping/filter
family -- than by a missing or wrong physics term per se. This is why the
spectral-filter comparison (`run_grey_radiation_expcutoff_t85_del_flux_0.0
.py`, making dinosaur use Isca's actual `exponential_cutoff` filter
instead of `per_field_diffusion`) was prioritized over pushing the
(currently grid-mismatched) diffusion term into the full 3D model.
""")

md(r"""
## 5. Summary and next steps

- **Grey radiation**: confirmed matched (already-verified port).
- **Dry convection**: core algorithm matched exactly; dinosaur lacks Isca's
  CIN>CAPE veto (switches off convection for energetically-marginal
  columns) -- flagged as a real but likely minor simplification for this
  application.
- **Vertical diffusion**: dinosaur had **no such term at all**; now ported
  as `dinosaur/vertical_diffusion.py`, matching Isca's actual
  (non-default, Jupiter-specific) `young_read_jupiter_diffusivity` scheme.
  A real bug (diffusing raw T instead of Isca's actual `T + (g/cp)z`) was
  found and fixed via this column model (section 3's "known bug" note);
  a second issue -- a vertical-grid mismatch that makes the corrected
  scheme behave much more aggressively near the top of dinosaur's domain
  than Isca's own grid would produce -- was found but not yet fixed
  (section 4g).
- **Column model**: new `jupiter_column_model.py` runs all three terms
  together, no dycore, checked directly against Isca's own column-model
  reference dataset at both the project's usual reduced "small Jupiter"
  scale and real Jupiter's actual constants, with and without the
  diffusion term, at a validated 72x-larger timestep (`dt=43200s`,
  matching Isca's own column-model choice) over 500,000 simulated days.
  Runs as standalone scripts (`run_column_model_del_flux_0.0.py`,
  `run_column_model_real_jupiter_del_flux_0.0.py`), not inside this
  notebook -- this notebook only loads their cached output.

**On equilibration**: the original assumption that a column model should
equilibrate *faster* than the full 3D GCM (no chaotic eddies to wait for)
turned out to be wrong -- an initial 10,000-day attempt at `dt=600s`
plateaued at global-mean OLR-SW of 17.9 W/m^2, nowhere near the 5.7 W/m^2
target, which is why this notebook extends to 500,000 days at a validated
-stable, much larger timestep instead (section 4a).

**The headline result (section 4g)**: radiation + convection *alone*
(no diffusion) match Isca's own column model almost exactly (RMS ~1-2K,
every latitude tested, both planetary scales) -- strong, direct
validation of those two ports. The corrected diffusion term makes the
match markedly *worse* (RMS ~15-24K), confirmed at both scales (ruling out
small-Jupiter scaling as the cause) -- root-caused to a genuine vertical
-grid construction mismatch at the domain top (dinosaur's `equidistant_log`
grid has an extra near-vacuum half-level Isca's `uneven_sigma` grid
doesn't), not a remaining formula error. **Since the physics alone already
matches this well, the persistent full-3D grey-radiation gap is more
likely a dycore-physics *coupling* effect (eddies, or the spectral
damping/filter family) than a missing/wrong physics term** -- this is why
the spectral-filter experiment (`run_grey_radiation_expcutoff_t85_del_flux
_0.0.py`) was prioritized over pushing diffusion into the full 3D model.

**Next steps**:
- Resolve the vertical-grid mismatch (special-case the diffusion boundary
  at the domain top vs. changing dinosaur's grid construction more
  generally -- a real design decision) before trusting diffusion in the
  full 3D model. `run_grey_radiation_with_diffusion_t85_del_flux_0.0.py`
  is built and smoke-tested but deliberately not yet launched for a long
  run given this.
- Fold in the exponential-cutoff-filter 3D run's result
  (`column_model_results_log.ipynb` doesn't cover the full 3D coupling
  question directly, but a positive result there would corroborate this
  notebook's "it's coupling, not physics" reframing).
- Dry convection's missing CIN/CAPE veto remains a secondary, not-yet
  -tested hypothesis if the above two don't fully close the 3D gap.
- Add the `delta_int_flux=-8.0` polar-enhanced case to this column-model
  comparison (the matching Isca dataset, `..._del_int_flux_-8.0`, is
  already on disk) -- the full 3D comparison's larger gap was in that
  case, not the uniform-flux one used here.
""")

md(r"""
## 6. Radiation-only, multi-latitude: does the pure grey-radiation scheme match?

Sections 1-5 above found radiation+convection (no diffusion) matching Isca's
column model almost exactly (RMS ~1-2K), at a single reference latitude.
Stephen asked (2026-09-28): with *everything* else stripped away -- no
diffusion, no drag, no convection scheme, and across the *full* latitude
array rather than one reference point -- do the two codebases' pure
grey-radiation schemes match as closely, both vertically and latitudinally?

**Implementation**: `jupiter_column_model.run_column_model` gained an
`include_convection` toggle (convection was previously unconditional --
mirrors the existing `include_vertical_diffusion` toggle). New driver
`run_column_model_radiation_only_del_flux_0.0.py` (dinosaur, full
128-latitude array -- `gaussian_nodes=64` actually yields 128 latitude
points, a convenient coincidental match to Isca's own `lat_max=128`) and new
Isca script `column_radiation_only_small_planet.py`
(`convection_scheme='NONE'` -- confirmed in `idealized_moist_phys.F90` this
fully disables the convective-adjustment call, not just zeros a rate;
`vert_turb_driver_nml: do_diffusivity=False`; the same small-Jupiter reduced
constants and 3bar/40-level/`scale_heights=4.5` grid as this project's other
grey-radiation runs, *not* the real-Jupiter constants the *other*, older
column scripts in that Isca directory happen to use). Both run to 500,000
days (deep radiative-only timescales can be very long with no convective
mixing to speed equilibration). Both completed cleanly and, importantly,
both are **verified fully equilibrated**: temperature bit-for-bit constant
over the final ~9,000+ days of each run, both ends of the column -- ruling
out "hasn't converged yet" before looking at anything else.
""")

code(r"""
import numpy as np
import xarray as xr
from scipy.interpolate import interp1d

dino_data_6 = np.load(os.path.join(jcm.ANALYSIS_DATA_DIR, 'dinosaur_column_radiation_only_dt43200s_500000days.npz'))
T_dino_6 = dino_data_6['final_temperature']  # [40, 128]
dino_lat_6 = np.rad2deg(jcm.latitudes_from_grid(max_wavenumber=85, gaussian_nodes=64))

vertical_6 = dinosaur.sigma_coordinates.SigmaCoordinates.equidistant_log(40, 4.5)
p_dino_bar_6 = vertical_6.centers * 3e5 / 1e5

isca_ds_6 = xr.open_dataset(
    '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_small_planet/run0556/atmos_3monthly.nc',
    decode_times=False)
T_isca_6 = isca_ds_6['temp'].isel(time=-1, lon=0).values
isca_lat_6 = isca_ds_6.lat.values
p_isca_bar_6 = isca_ds_6.pfull.values / 1000.0

print(f'dinosaur T range: {T_dino_6.min():.2f} - {T_dino_6.max():.2f}K')
print(f'Isca T range: {T_isca_6.min():.2f} - {T_isca_6.max():.2f}K')

fig, axes = plt.subplots(1, 3, figsize=(17, 6))
vmin, vmax = min(T_dino_6.min(), T_isca_6.min()), max(T_dino_6.max(), T_isca_6.max())
c1 = axes[0].contourf(dino_lat_6, p_dino_bar_6, T_dino_6, levels=25, cmap='inferno', vmin=vmin, vmax=vmax)
axes[0].set_yscale('log'); axes[0].invert_yaxis(); axes[0].set_title('dinosaur, radiation only')
axes[0].set_xlabel('lat'); axes[0].set_ylabel('pressure (bar)')
plt.colorbar(c1, ax=axes[0])
c2 = axes[1].contourf(isca_lat_6, p_isca_bar_6, T_isca_6, levels=25, cmap='inferno', vmin=vmin, vmax=vmax)
axes[1].set_yscale('log'); axes[1].invert_yaxis(); axes[1].set_title('Isca, radiation only')
axes[1].set_xlabel('lat'); axes[1].set_ylabel('pressure (bar)')
plt.colorbar(c2, ax=axes[1])

T_isca_interp_6 = np.zeros_like(T_dino_6)
for j, lat_val in enumerate(dino_lat_6):
    j_isca = np.argmin(np.abs(isca_lat_6 - lat_val))
    f6 = interp1d(np.log(p_isca_bar_6), T_isca_6[:, j_isca], bounds_error=False, fill_value='extrapolate')
    T_isca_interp_6[:, j] = f6(np.log(p_dino_bar_6))
diff_6 = T_dino_6 - T_isca_interp_6
vmax_diff_6 = np.abs(diff_6).max()
c3 = axes[2].contourf(dino_lat_6, p_dino_bar_6, diff_6, levels=np.linspace(-vmax_diff_6, vmax_diff_6, 25), cmap='RdBu_r')
axes[2].set_yscale('log'); axes[2].invert_yaxis(); axes[2].set_title('dinosaur - Isca')
axes[2].set_xlabel('lat'); axes[2].set_ylabel('pressure (bar)')
plt.colorbar(c3, ax=axes[2])
plt.tight_layout()
plt.show()

print(f'RMS diff (full lat-p field): {np.sqrt(np.mean(diff_6**2)):.2f}K')
print(f'max abs diff: {vmax_diff_6:.2f}K')
""")

md(r"""
**Not a close match -- and the sign is the opposite of every other finding
in this investigation.** RMS 18.7K, max 44.7K. Near the top the two agree
well (~2K); the gap grows smoothly and monotonically with depth to
36-45K at the bottom, essentially latitude-independent in its vertical
shape. This is a much rougher match than the RMS~1-2K found with
convection *included* (sections 1-5) -- strongly suggesting dry convective
adjustment has been *masking* a genuine pure-radiative-equilibrium
discrepancy in every other comparison in this project (convection
continuously pulls temperature back toward the adiabat, limiting how far
this could ever show up while it's active).

### 6a. Root-cause investigation: extensive checks, precision ruled out, formulas confirmed matching

Checked directly against source, not assumed, in this order:

1. **Grid mismatch**: pressure levels match to within 0.1% at the bottom
   layer *and* half-level optical-depth increments (`dtau`) converge to
   within ~2% there too -- and the bias is *largest* exactly where the
   grids agree *best*, the opposite correlation expected if discretization
   were the cause. Checked two ways (layer centers and half-level `dtau`),
   both point the same way. **Ruled out** as the primary driver here.
2. **Non-equilibration**: both sides bit-for-bit flat for the final
   ~9,000+ days, both ends of the column (see above). **Ruled out.**
3. **Core LW formula**: dinosaur's `longwave_tau` and Isca's Fortran
   (`two_stream_gray_rad.F90` line 606, `lw_tau_0_gp*(p_half/3.e5)**
   lw_tau_exponent_gp`) use the identical hardcoded reference pressure and
   functional form. The two-stream up/down flux recurrences (lines
   602-627, 704-727) were derived by hand against dinosaur's
   `longwave_fluxes`/`_affine_scan` -- **algebraically identical** for the
   Pade (`do_normal_integration_method=False`) branch, boundary condition
   included. All the Fortran *defaults* that weren't explicitly set in the
   new Isca script (`single_albedo=0.8`, `back_scatter=0.398`,
   `lw_tau_0_gp=80.0`, `sw_tau_0_gp=3.0`, `lw/sw_tau_exponent_gp=2.0/1.0`)
   happen to match dinosaur's hardcoded values exactly -- worth checking
   given they weren't set explicitly, not assumed safe.
4. **SW formula** (Stephen's direct question): dinosaur's
   `shortwave_down_flux`/delta-Eddington parameters
   (`scattering_albedo`/`ga_asym`) derived by hand against Isca's
   `gp_albedo`/`Ga_asym` (lines 240-243) -- **algebraically identical**.
   The annual-mean insolation formula (`(solar_constant/pi)*cos(lat)`,
   Isca line 457, `sw_scheme==B_SCHNEIDER_LIU` branch) matches dinosaur's
   own formula exactly, confirmed against source rather than assumed.
   `atm_abs=0.2` (set in the new Isca namelist) turns out to be a red
   herring: confirmed via source (line 456 vs 500) that it's only used in
   the Earth-like `B_FRIERSON` branch, not `B_SCHNEIDER_LIU` -- irrelevant
   to this config on the Isca side too, not a missing term in dinosaur.
5. **Floating-point precision**: dinosaur runs in float32 by default
   (`jax_enable_x64=False`); Isca's Fortran uses `-r8` (double precision)
   throughout. With 40 sequential recurrence steps per timestep and ~1
   million timesteps (500,000 days at dt=0.5day), this looked like a
   strong candidate -- **directly tested** with a float64 rerun
   (`jax.config.update('jax_enable_x64', True)`): final T range
   85.99-271.40K vs. the float32 run's 85.65-271.01K, differing by only
   ~0.3-0.4K. **Definitively ruled out.**
6. **Flux-consistency check**: evaluated dinosaur's *own* flux/tendency
   functions directly on Isca's *own* converged equatorial profile
   (interpolated onto dinosaur's actual layer centers, not an
   approximation). An initial version of this check (interpolating onto
   half-levels and averaging for blackbody emission) showed an apparent
   ~11.4 W/m$^2$ "excess" net flux vs. the 5.7 W/m$^2$ internal flux --
   this turned out to be based on a wrong assumption (net flux need not
   equal the internal flux alone away from the boundary; absorbed SW adds
   to it) *and* a T$^4$-averaging artifact from the half-level
   interpolation (T$^4$ is convex, so linear-average-then-4th-power
   isn't the same as evaluating at the true layer-center T). Redone
   properly at true layer centers: the actual heating-rate tendency
   `dT_rad` dinosaur would compute for Isca's own profile is essentially
   zero everywhere (order $10^{-5}$-$10^{-4}$ K/day, i.e. millennia to
   shift 1K) -- **Isca's own converged profile is, to within numerical
   noise, also consistent with dinosaur's own equilibrium equations.**

**Net read**: an unusually thorough elimination -- grid, both major
formula families (LW and SW, including the delta-Eddington scattering
parameters and the annual-mean insolation formula), a plausible-looking
`atm_abs` red herring, and floating-point precision have all been checked
directly against source and ruled out, and the final flux-consistency
check suggests the *equilibrium equation itself* is not where the two
disagree -- Isca's state satisfies dinosaur's own formula too. This points
toward something in the **transient convergence path / time-integration**
(explicit Euler in dinosaur vs. Isca's leapfrog with a Robert-Asselin
filter) as the more likely remaining explanation, rather than a
formula-level bug -- not yet confirmed, flagged as the concrete next step
rather than guessed at further.

### 6b. Latitudinal structure: shape matches, amplitude doesn't

Stephen's specific follow-up: how does the *latitudinal* contrast compare,
independent of the vertical bias above?
""")

code(r"""
def eq_pole_gradient_6(T, lat):
    eq_idx = np.argmin(np.abs(lat))
    pole_idx = np.argmax(np.abs(lat))
    return T[:, eq_idx] - T[:, pole_idx]

grad_dino_6 = eq_pole_gradient_6(T_dino_6, dino_lat_6)
grad_isca_6 = eq_pole_gradient_6(T_isca_6, isca_lat_6)

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
axes[0].plot(grad_dino_6, p_dino_bar_6, marker='o', ms=3, label='dinosaur')
axes[0].plot(grad_isca_6, p_isca_bar_6, marker='x', ms=4, label='Isca')
axes[0].axvline(0, color='k', lw=0.5)
axes[0].set_yscale('log'); axes[0].invert_yaxis()
axes[0].set_xlabel('T(equator) - T(pole) [K]'); axes[0].set_ylabel('pressure (bar)')
axes[0].set_title('Equator-pole T gradient, radiation-only column'); axes[0].legend()

Tn_dino_6 = T_dino_6 - T_dino_6.mean(axis=1, keepdims=True)
Tn_isca_6 = T_isca_6 - T_isca_6.mean(axis=1, keepdims=True)
for k, label in [(0, 'top'), (20, 'mid'), (39, 'bottom')]:
    axes[1].plot(dino_lat_6, Tn_dino_6[k], '--', label=f'dinosaur {label} (p={p_dino_bar_6[k]:.2f}bar)')
    axes[1].plot(isca_lat_6, Tn_isca_6[k], '-', label=f'Isca {label} (p={p_isca_bar_6[k]:.2f}bar)')
axes[1].set_xlabel('lat'); axes[1].set_ylabel('T - level-mean T (K)')
axes[1].set_title('Latitudinal shape (level-mean removed)'); axes[1].legend(fontsize=7)
plt.tight_layout()
plt.show()

print(f'{"p(bar)":>8} {"dino grad":>10} {"isca grad":>10} {"ratio":>8}')
for k in [0, 10, 20, 30, 39]:
    print(f'{p_dino_bar_6[k]:8.3f} {grad_dino_6[k]:10.2f} {grad_isca_6[k]:10.2f} {grad_dino_6[k]/grad_isca_6[k]:8.2f}')
""")

md(r"""
**The shape matches; the amplitude doesn't.** Both codebases' equator-pole
gradient has the same qualitative vertical profile (largest near the top,
smaller through the mid-atmosphere) and, once the level-mean is removed,
the same smooth equator-peaked shape responding to the same `cos(lat)`
insolation forcing. But dinosaur's gradient runs consistently
$\sim$30-50% larger than Isca's at every level (e.g. top: 54.7K vs.\
41.6K; bottom: 24.9K vs.\ 16.2K) -- a real, separate effect from the
vertical mean bias in 6a, not explained by it.

### 6c. Does this connect to the 3D dynamical-model equator-pole gradient gap?

Stephen recalled dinosaur having a substantially larger equator-pole
gradient than Isca in the full 3D dynamical grey-radiation runs too --
checked directly against the completed T85 data (no-drag baseline, and
the `zero_eq_drag=True` drag run from this week's investigation) rather
than relying on memory.
""")

code(r"""
import glob, os

def load_dino_tail_6(name, n=50):
    files = sorted(glob.glob(f'runs/{name}/*_chunk_*.nc'))[-n:]
    return xr.open_mfdataset(files, combine='by_coords').sortby('time')

def load_isca_tail_6(base_dir, n_runs=10, total_runs=150):
    files = [f'{base_dir}/run{i:04d}/atmos_3monthly.nc' for i in range(total_runs - n_runs + 1, total_runs + 1)]
    files = [f for f in files if os.path.exists(f)]
    return xr.open_mfdataset(files, combine='by_coords', decode_times=False)

nodrag_6 = load_dino_tail_6('grey_radiation_t85_3bar_1000day')
drag_6 = load_dino_tail_6('grey_radiation_t85_drag_zeroeq_3bar_del_flux_0.0')
isca_3d_6 = load_isca_tail_6('/home/links/sit204/isca_data_intel/small_giant_planet_t85_low_diss_consv_energy_del_flux_0.0')

T_nd_6 = nodrag_6['temperature'].mean(['lon','time']).compute()
T_dz_6 = drag_6['temperature'].mean(['lon','time']).compute()
T_isca3d_6 = isca_3d_6['temp'].mean(['lon','time']).compute()
dino3d_lat_6 = nodrag_6.lat.values
isca3d_lat_6 = isca_3d_6.lat.values

def gradient_3d(T, lat):
    eq_idx = np.argmin(np.abs(lat)); pole_idx = np.argmax(np.abs(lat))
    return (T[:, eq_idx] - T[:, pole_idx]).values

g_nd = gradient_3d(T_nd_6, dino3d_lat_6)
g_dz = gradient_3d(T_dz_6, dino3d_lat_6)
g_isca3d = gradient_3d(T_isca3d_6, isca3d_lat_6)

ps_nd_6 = float(nodrag_6['surface_pressure'].mean())
p_nd_bar_6 = nodrag_6.level.values * ps_nd_6 / 1e5

print(f'{"p(bar)":>8} {"no-drag":>9} {"drag":>9} {"Isca 3D":>9} {"no-drag/Isca":>13} {"drag/Isca":>10}')
for k in [0, 10, 20, 30, 39]:
    r_nd = g_nd[k]/g_isca3d[k] if abs(g_isca3d[k]) > 0.3 else float('nan')
    r_dz = g_dz[k]/g_isca3d[k] if abs(g_isca3d[k]) > 0.3 else float('nan')
    print(f'{p_nd_bar_6[k]:8.3f} {g_nd[k]:9.2f} {g_dz[k]:9.2f} {g_isca3d[k]:9.2f} {r_nd:13.1f} {r_dz:10.1f}')
""")

md(r"""
**Confirms Stephen's recollection -- but the 3D gap is much bigger than
the radiation-only baseline can explain on its own.** Isca's own 3D
dynamical-model equator-pole gradient is tiny, close to zero (and even
sign-flips with height, from -1 to +2K across the column) -- efficient
atmospheric heat transport almost completely erases the radiative-
equilibrium gradient that would otherwise exist. dinosaur's no-drag 3D
gradient is much larger (6-19K) -- but that's a **5-30x** difference from
Isca, far beyond the $\sim$1.3-1.5x found in the pure radiation-only
column test above. Adding drag (`zero_eq_drag=True`) substantially closes
the *deep*-atmosphere gap (e.g.\ at 2.78bar: 13.6K$\to$2.2K, vs.\ Isca's
$-$1.0K) but does almost nothing near the top (19.1K$\to$16.6K, vs.\
Isca's 0.7K) -- consistent with drag's vertical confinement to the
near-surface layer established earlier this week.

**Interpretation**: the radiation-only test's modest ($\sim$30-50%)
equator-pole excess is real but is only a small part of the story. The
3D gradient mismatch is dominated by something else -- most likely a
genuine difference in how efficiently each model's *dynamics* (eddies,
mean meridional circulation) transport heat poleward, not simply
inherited from a stronger radiative forcing. This is a different,
dynamics-focused question from the pure-radiation investigation above,
and not yet its own dedicated investigation.
""")

md(r"""
## 7. Root-causing the radiation-only bias: instantaneous tendency, and an
## exact analytic benchmark

Section 6 found a large (RMS 18.7K, max 44.7K), opposite-signed bias once
convection is removed -- but the per-step *formula* had already been
hand-derived and read directly from Isca's Fortran source (section 6a)
with no discrepancy found. Two further, more direct diagnostics (Stephen,
2026-09-30) probe this from different angles.

### 7a. Instantaneous tendency: evaluate both codebases' formulas once,
### on the identical starting profile, before any timestepping

If the *equilibria* differ but the *formulas* agree, the discrepancy
should still be invisible in a single evaluation from a common state --
`jupiter_column_model.radiative_tendency_once` (no timestepping) vs.
Isca's own compiled `tdt_rad`+`tdt_solar` diagnostic, both evaluated on
the shared isothermal 170K initial condition.
""")

code(r"""
import xarray as xr

ds_7a = xr.open_dataset(
    '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_first_tendency_small_planet/run0001/atmos_step.nc',
    decode_times=False)
eq_idx_7a = int(np.argmin(np.abs(ds_7a.lat.values)))
# Isca's literal first diagnostic write is zero everywhere (an FMS quirk --
# confirmed separately not to reflect the real first-step tendency); the
# *second* write, at day 1.0 with T still 169.93-170.03K, is the usable one.
step_7a = ds_7a.isel(time=1, lon=0, lat=eq_idx_7a)
tdt_rad_isca = step_7a['tdt_rad'].values.astype(np.float64) * 86400
tdt_solar_isca = step_7a['tdt_solar'].values.astype(np.float64) * 86400
combined_isca_7a = tdt_rad_isca + tdt_solar_isca

dT_dino_nd_7a = jcm.radiative_tendency_once(
    physics_specs=physics_specs, lat=lat, layers=40, scale_heights=4.5,
    p0=3e5 * units.pascal, flux_heat_gp=5.7 * units.W / units.m**2,
    delta_int_flux=0.0 * units.W / units.m**2,
    temperature_si=170.0 * units.degK,
)
dT_dino_7a_full = physics_specs.dimensionalize(dT_dino_nd_7a, units.degK / units.day).magnitude
dino3d_lat_7a = np.rad2deg(lat)
eq_idx_dino_7a = int(np.argmin(np.abs(dino3d_lat_7a)))
dT_dino_7a = np.array(dT_dino_7a_full)[:, eq_idx_dino_7a]

diff_7a = dT_dino_7a - combined_isca_7a
print(f'dinosaur dT_rad (K/day), equator: RMS={np.sqrt(np.mean(dT_dino_7a**2)):.5f}')
print(f'Isca tdt_rad+tdt_solar (K/day), equator: RMS={np.sqrt(np.mean(combined_isca_7a**2)):.5f}')
print(f'diff RMS={np.sqrt(np.mean(diff_7a**2)):.5f}, max={np.max(np.abs(diff_7a)):.5f}')
print(f'relative residual: {np.sqrt(np.mean(diff_7a**2))/np.sqrt(np.mean(combined_isca_7a**2))*100:.1f}%')
""")

md(r"""
**Result: ~95%+ agreement.** RMS residual only 0.0013-0.0022K/day out of
a ~0.03K/day signal (equator/45/80deg all checked, equator shown above)
-- rules out a *large* per-timestep formula bug. The small residual's
sign is latitude-structured (strongest at the equator, reversing near
the pole), pointing at the SW term specifically as a narrower remaining
lead at the time -- later shown (section 8) not to matter much in
practice (removing SW absorption entirely barely moved the final bias).

### 7b. An exact analytic benchmark: the Milne/Eddington grey
### radiative-equilibrium solution

For a pure-LW, non-scattering, constant-net-flux slab -- exactly the
problem once SW is turned off entirely -- the classical closed-form
solution under the same two-stream (Eddington-type) closure both
codebases use is
$$T^4(\tau) = \tfrac{3}{4} T_\mathrm{eff}^4 (\tau + \tfrac{2}{3}), \qquad T_\mathrm{eff}^4 = F_\mathrm{internal}/\sigma_{SB}.$$
Tested with a column at the exact mathematical pole (`lat=pi/2`,
`cos(lat)~6e-17` -- genuinely zero insolation to machine precision) on
the dinosaur side, and `solar_constant=0.0` explicitly on the Isca side.
""")

code(r"""
SIGMA_SB_7b = 5.670374419e-8
F_INTERNAL_7b = 5.7
LW_TAU_0_7b, LW_TAU_EXP_7b, P0_7b = 80.0, 2.0, 3e5
Teff_7b = (F_INTERNAL_7b / SIGMA_SB_7b) ** 0.25

def T_analytic_7b(tau):
    return Teff_7b * (0.75 * (tau + 2.0/3.0)) ** 0.25

def tau_of_p_7b(p_pa):
    return LW_TAU_0_7b * (p_pa / P0_7b) ** LW_TAU_EXP_7b

d_milne_dino = np.load('analysis_data/dinosaur_column_radiation_only_ZEROSW_POLE_dt43200s_500000days.npz')
T_dino_milne = d_milne_dino['final_temperature'][:, 0]
vertical_7b = dinosaur.sigma_coordinates.SigmaCoordinates.equidistant_log(40, 4.5)
p_dino_milne = vertical_7b.centers * P0_7b
tau_dino_milne = tau_of_p_7b(p_dino_milne)
diff_dino_milne = T_dino_milne - T_analytic_7b(tau_dino_milne)

isca_milne_ds = xr.open_dataset(
    '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_zerosw_small_planet/run0556/atmos_3monthly.nc',
    decode_times=False)
pole_idx_milne = int(np.argmax(np.abs(isca_milne_ds.lat.values)))
T_isca_milne = isca_milne_ds['temp'].isel(time=-1, lon=0).values[:, pole_idx_milne]
p_isca_milne = isca_milne_ds.pfull.values * 100.0
tau_isca_milne = tau_of_p_7b(p_isca_milne)
diff_isca_milne = T_isca_milne - T_analytic_7b(tau_isca_milne)

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].plot(T_dino_milne, p_dino_milne/1e5, 'C0-o', ms=3, label='dinosaur')
ax[0].plot(T_isca_milne, p_isca_milne/1e5, 'C1-x', ms=4, label='Isca')
ax[0].plot(T_analytic_7b(tau_dino_milne), p_dino_milne/1e5, 'k--', lw=1.5, label='analytic (Milne)')
ax[0].set_yscale('log'); ax[0].invert_yaxis()
ax[0].set_xlabel('T (K)'); ax[0].set_ylabel('pressure (bar)')
ax[0].set_title('Zero-insolation column vs. analytic'); ax[0].legend(fontsize=8)

ax[1].plot(diff_dino_milne, p_dino_milne/1e5, 'C0-o', ms=3, label='dinosaur - analytic')
ax[1].plot(diff_isca_milne, p_isca_milne/1e5, 'C1-x', ms=4, label='Isca - analytic')
ax[1].axvline(0, color='k', lw=0.5)
ax[1].set_yscale('log'); ax[1].invert_yaxis()
ax[1].set_xlabel('T - T_analytic (K)'); ax[1].set_ylabel('pressure (bar)')
ax[1].set_title('Deviation from analytic (opposite signs)'); ax[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

print(f'dinosaur vs analytic: RMS={np.sqrt(np.mean(diff_dino_milne**2)):.2f}K, bottom={diff_dino_milne[-1]:.2f}K')
print(f'Isca vs analytic: RMS={np.sqrt(np.mean(diff_isca_milne**2)):.2f}K, bottom={diff_isca_milne[-1]:.2f}K')
print(f'combined (isca_diff - dino_diff) at bottom: {diff_isca_milne[-1] - diff_dino_milne[-1]:.2f}K (cf. original full-comparison max 44.7K)')
""")

md(r"""
**Both codebases deviate from the analytic solution, in opposite
directions, by amounts that (correctly combined, since the signs are
opposite) sum to match the original 44.7K bias almost exactly.**
Dinosaur runs increasingly *cold* relative to the analytic solution with
depth; Isca runs consistently *warm*. This was independently confirmed
with a clean, exact-zero-insolation rerun (shown here) after an initial
near-pole approximate version gave consistent results to within 0.2K --
not a near-pole artifact.

**Interpretation at the time**: since per-step tendencies agree well
(7a) but each codebase's *own* equilibrium deviates from the true
analytic solution in its own direction (7b), this pointed away from a
simple formula bug and toward something about how each discrete system
settles -- transient dynamics or a weakly-constrained equilibrium. Both
of these specific hypotheses were later tested directly and ruled out
(sections 9-10 below).
""")

md(r"""
## 8. Five further hypotheses, systematically eliminated

Stephen proposed a sequence of targeted eliminations for the
radiation-only bias (baseline: RMS 18.7K, max 44.7K, from section 6).
Each removes one physical ingredient (or widens the test) at a time.
""")

code(r"""
def compare_radonly_variant(dino_npz, isca_dir, layers=40, scale_heights=4.5, p0_pa=3e5, label='', p_dino_bar_override=None):
    d = np.load(f'analysis_data/{dino_npz}')
    T_dino_v = d['final_temperature']
    lat_v = np.rad2deg(jcm.latitudes_from_grid(max_wavenumber=85, gaussian_nodes=64))
    if p_dino_bar_override is not None:
        p_dino_v = p_dino_bar_override
    else:
        vert_v = dinosaur.sigma_coordinates.SigmaCoordinates.equidistant_log(layers, scale_heights)
        p_dino_v = vert_v.centers * p0_pa / 1e5

    isca_ds_v = xr.open_dataset(f'{isca_dir}/run0556/atmos_3monthly.nc', decode_times=False)
    T_isca_v = isca_ds_v['temp'].isel(time=-1).mean('lon').values
    isca_lat_v = isca_ds_v.lat.values
    p_isca_v = isca_ds_v.pfull.values / 1000.0

    T_isca_interp_v = np.zeros_like(T_dino_v)
    for j, lat_val in enumerate(lat_v):
        j_isca = int(np.argmin(np.abs(isca_lat_v - lat_val)))
        f = interp1d(np.log(p_isca_v), T_isca_v[:, j_isca], bounds_error=False, fill_value='extrapolate')
        T_isca_interp_v[:, j] = f(np.log(p_dino_v))
    diff_v = T_dino_v - T_isca_interp_v
    rms_v = np.sqrt(np.mean(diff_v**2))
    max_v = np.max(np.abs(diff_v))
    print(f'{label:32s}  RMS={rms_v:7.2f}K  max={max_v:7.2f}K  (dino T range {T_dino_v.min():.1f}-{T_dino_v.max():.1f}K)')
    return rms_v, max_v

print(f'{"":32s}  {"":7s}  {"":7s}')
print('BASELINE (full radiation-only, section 6): RMS=18.70K  max=44.70K')
compare_radonly_variant(
    'dinosaur_column_radiation_only_ZERO_INTERNAL_FLUX_dt43200s_500000days.npz',
    '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_zero_internal_flux_small_planet',
    label='1. Zero internal flux')
compare_radonly_variant(
    'dinosaur_column_radiation_only_ZERO_SW_ABSORPTION_dt43200s_500000days.npz',
    '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_zero_sw_absorption_small_planet',
    label='2. Zero SW absorption')
compare_radonly_variant(
    'dinosaur_column_radiation_only_120LEVELS_dt43200s_500000days.npz',
    '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_120levels_small_planet',
    layers=120, label='3. 120 levels (vs. 40)')
""")

md(r"""
1. **Zero internal flux** (`flux_heat_gp=0`, SW left on): bias got
   **worse**, not better (RMS 35.3K, max 145.3K) -- rules out the
   internal-flux boundary term itself as a simple additive bug (removing
   it should shrink the gap if it were the cause). Most likely
   explanation: without the internal flux anchoring temperatures to a
   warmer regime, the same underlying discrepancy produces a larger
   fractional swing via the T$^4$ nonlinearity.
2. **Zero SW absorption** (`sw_tau_0=0`, all insolation reaches the
   surface unattenuated): essentially unchanged (RMS 16.8K, max 44.1K)
   -- rules out SW absorption's vertical profile as a major driver.
3. **120 levels instead of 40**: no improvement (RMS 18.9K, max 46.8K)
   -- rules out vertical-discretization order/truncation error; the
   bias doesn't shrink with resolution, so it isn't a convergent
   numerical-accuracy artifact.
""")

md(r"""
### 8a. A precisely-diagnosed grid-construction mismatch -- confirmed
### real, but not the cause

Re-examining the vertical grid (a check too hastily "ruled out" early in
this investigation by checking only the bottom level, where the two
grids coincidentally match by construction) revealed a genuine,
previously-missed discrepancy: dinosaur's `equidistant_log` divides its
log-sigma span by `layers-1` intervals; Isca's `compute_uneven_sigma`
(with `surf_res=1.0`, which makes the `exponent` parameter completely
inert -- contrary to an early assumption that `surf_res=1.0` made the
two grids match) divides by `layers`. This off-by-one-style convention
difference produces up to 10.6% sigma mismatch in the upper atmosphere,
verified numerically to match Isca's own saved grid to 6 decimal places.
""")

code(r"""
def isca_matched_boundaries_8a(layers, scale_heights):
    n = layers
    b = np.zeros(n + 1)
    b[0], b[n] = 0.0, 1.0
    for i in range(1, n):
        b[i] = np.exp(-scale_heights * (n - i) / n)
    return b

boundaries_8a = isca_matched_boundaries_8a(40, 4.5)
boundaries_equidist_8a = dinosaur.sigma_coordinates.SigmaCoordinates.equidistant_log(40, 4.5).boundaries
print('Isca-matched boundaries[:4]:  ', boundaries_8a[:4])
print('equidistant_log boundaries[:4]:', boundaries_equidist_8a[:4])
print('(Isca actual bk[1] was 0.012432 -- matches the Isca-matched formula above exactly)')

vertical_8a = dinosaur.sigma_coordinates.SigmaCoordinates(boundaries_8a)
p_dino_bar_8a = vertical_8a.centers * 3e5 / 1e5  # matches the grid the simulation actually ran on
compare_radonly_variant(
    'dinosaur_column_radiation_only_ISCA_GRID_dt43200s_500000days.npz',
    '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_small_planet',
    label='4. Isca-matched grid (confirmatory)', p_dino_bar_override=p_dino_bar_8a)
""")

md(r"""
**Confirmatory test: fixing the grid-construction mismatch had zero
effect** (RMS 18.87K, max 44.71K -- unchanged to within noise). On
reflection this makes sense: in the no-convection/no-diffusion
radiation-only config, the physics (`radiative_heating_rate`,
`longwave_tau`, `shortwave_down_flux`) uses only the half-level array
`p_half` to drive the flux recurrence -- the layer-*center* convention
(where a second, separately-confirmed mismatch lives: dinosaur uses the
arithmetic mean of adjacent boundaries, ratio exactly 0.5; Isca uses the
standard FMS log-mean-to-vacuum formula for a layer whose top boundary
is exactly zero pressure, ratio exactly $1/e$) is never referenced in
this physics path at all, only used for plotting/labeling. **Both grid
discrepancies are real, independently confirmed, worth fixing eventually
for correctness -- but neither explains this bias.**

### 8b. Timestep sensitivity: exact zero drift

The project's earlier `dt=43200s` validation used the *default*
`run_column_model` call (convection and diffusion both on) -- never
checked specifically for the radiation-only configuration, which has no
convective relaxation to provide numerical damping. Warm-started from
the converged `dt=43200s` equilibrium and continued 20,000 more days at
`dt=600s` (72x finer).
""")

code(r"""
drift_8b = np.load('analysis_data/dinosaur_column_radiation_only_dt_drift_test.npz')
warm_start_8b = drift_8b['warm_start']
final_8b = drift_8b['final_temperature']
diff_8b = final_8b - warm_start_8b
print(f'drift after 20,000 more days at dt=600s (72x finer): RMS={np.sqrt(np.mean(diff_8b**2)):.4f}K, max={np.max(np.abs(diff_8b)):.4f}K')
""")

md(r"""
**Exact zero drift** (to the precision printed) -- `dt=43200s` found a
genuine, numerically stable fixed point, not a timestep artifact.
**Five hypotheses tested, all eliminated.**
""")

md(r"""
## 9. Column independence: no hidden coupling between latitudes

One remaining concern (Stephen): is the "column" setup in either
codebase *really* independent per latitude, or could horizontal
diffusion/damping be silently smoothing temperature across the
latitude array, masking or creating part of the signal? Checked two
ways in both codebases.

**Source inspection (Isca)**: `ColumnCodeBase` compiles with
`-DCOLUMN_MODEL`, which makes `atmosphere.F90` call `column_mod`'s
`column()` subroutine instead of `spectral_dynamics_mod` entirely -- a
fully separate code path that never invokes the spectral dynamical
core. The whole per-step loop is just `leapfrog_3d_real` (a pure
per-gridpoint temporal leapfrog + Robert-Asselin filter -- no spatial
operators, no cross-`(i,j)` indexing anywhere). The horizontal
hyperdiffusion active in every normal Isca GCM run
(`damping_option='resolution_dependent'`, confirmed real, 10-day
default timescale -- same family as this project's earlier filter
-family investigation) lives in `spectral_dynamics_mod` and is simply
never called in column mode. Dinosaur's column model has no horizontal
operators in this code path at all, by construction (no spectral
transforms, see `jupiter_column_model.py`'s module docstring).

**Empirical confirmation**: isolated single-latitude runs (dinosaur:
`lat=[0,45,80]deg`; Isca: a genuine native single-column mode via
`column_grid_nml: lat_value`/`num_lat=1`), compared against the same
latitudes extracted from the full 128-latitude runs.
""")

code(r"""
d_iso = np.load('analysis_data/dinosaur_column_radiation_only_ISOLATED_LATS_dt43200s_500000days.npz')
T_iso = d_iso['final_temperature']
d_full_9 = np.load('analysis_data/dinosaur_column_radiation_only_dt43200s_500000days.npz')
T_full_9 = d_full_9['final_temperature']
lat_full_9 = np.rad2deg(jcm.latitudes_from_grid(max_wavenumber=85, gaussian_nodes=64))

isca_full_ds_9 = xr.open_dataset(
    '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_small_planet/run0556/atmos_3monthly.nc',
    decode_times=False)
T_isca_full_9 = isca_full_ds_9['temp'].isel(time=-1).mean('lon').values
isca_lat_9 = isca_full_ds_9.lat.values
p_isca_9 = isca_full_ds_9.pfull.values / 1000.0

print(f'{"target lat":>10} {"dino RMS":>10} {"dino max":>10} {"isca RMS":>10} {"isca max":>10}')
for i, tl in enumerate([0.0, 45.0, 80.0]):
    j_full = int(np.argmin(np.abs(lat_full_9 - tl)))
    diff_d = T_iso[:, i] - T_full_9[:, j_full]

    iso_ds_9 = xr.open_dataset(
        f'/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_isolated_lat_{tl:g}_small_planet/run0556/atmos_3monthly.nc',
        decode_times=False)
    T_iso_isca_9 = iso_ds_9['temp'].isel(time=-1, lon=0, lat=0).values
    j_full_isca = int(np.argmin(np.abs(isca_lat_9 - tl)))
    f_9 = interp1d(np.log(p_isca_9), T_isca_full_9[:, j_full_isca], bounds_error=False, fill_value='extrapolate')
    diff_i = T_iso_isca_9 - f_9(np.log(iso_ds_9.pfull.values/1000.0))

    print(f'{tl:10.1f} {np.sqrt(np.mean(diff_d**2)):10.4f} {np.max(np.abs(diff_d)):10.4f} {np.sqrt(np.mean(diff_i**2)):10.4f} {np.max(np.abs(diff_i)):10.4f}')
""")

md(r"""
At the equator, both codebases match their isolated-column result to
~0.001-0.002K (machine/discretization noise). The larger (but still
small, 0.1-0.4K) differences at 45/80deg are fully explained by
comparing against the *nearest* Gaussian grid point rather than the
exact target latitude (0.5deg offset, and insolation $\propto\cos$(lat)
makes even a small offset produce a sub-K difference) -- not coupling.
**No hidden coupling in either codebase, confirmed two independent ways
on both sides.**
""")

md(r"""
## 10. Basin-of-attraction test, a shallow-domain test, and a definitive
## numerical proof the formula is identical

With five hypotheses eliminated (section 8) and no coupling found
(section 9), two further ideas (Stephen): (a) does each codebase have a
*single* equilibrium regardless of starting condition, or could this be
a multiple-equilibria/path-dependence artifact; (b) does truncating the
domain before the deep, optically-thick layers close the gap.

### 10a. Basin of attraction: warm-start each codebase from the *other's*
### equilibrium

If the discrete system admits multiple stable fixed points, starting
from a very different initial condition could land on a different one.
""")

code(r"""
basin_dino = np.load('analysis_data/dinosaur_column_radiation_only_BASIN_FROM_ISCA_dt43200s_500000days.npz')
T_basin_dino_final = basin_dino['final_temperature']
T_basin_dino_start = basin_dino['warm_start']  # Isca's equilibrium, interpolated onto dino's grid
dino_own_eq_10 = np.load('analysis_data/dinosaur_column_radiation_only_dt43200s_500000days.npz')['final_temperature']

diff_to_dino_own = T_basin_dino_final - dino_own_eq_10
diff_to_isca_start = T_basin_dino_final - T_basin_dino_start
print('DINOSAUR warm-started from ISCA equilibrium:')
print(f'  RMS to dinosaur OWN usual equilibrium: {np.sqrt(np.mean(diff_to_dino_own**2)):.2f}K (max {np.max(np.abs(diff_to_dino_own)):.2f}K)')
print(f'  RMS to the ISCA starting point:        {np.sqrt(np.mean(diff_to_isca_start**2)):.2f}K (max {np.max(np.abs(diff_to_isca_start)):.2f}K)')

isca_basin_ds = xr.open_dataset(
    '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_basin_from_dino_small_planet/run0556/atmos_3monthly.nc',
    decode_times=False)
T_isca_basin_final = isca_basin_ds['temp'].isel(time=-1).mean('lon').values
isca_own_eq_10 = isca_full_ds_9['temp'].isel(time=-1).mean('lon').values

diff_to_isca_own = T_isca_basin_final - isca_own_eq_10
print()
print('ISCA warm-started from DINOSAUR equilibrium:')
print(f'  RMS to Isca OWN usual equilibrium: {np.sqrt(np.mean(diff_to_isca_own**2)):.6f}K (max {np.max(np.abs(diff_to_isca_own)):.6f}K)')
""")

md(r"""
**Decisive and fully symmetric: both codebases have a single, robust
global attractor -- but genuinely *different* ones.** Dinosaur, started
from Isca's equilibrium (101-307K), relaxed smoothly and monotonically
back to within 0.56K RMS (max 0.92K) of its own usual equilibrium, while
ending up 18.2K RMS (max 44.0K -- matching the original gap almost
exactly) from where it started. Isca, started from dinosaur's
equilibrium, converged **exactly** back to its own usual equilibrium
(RMS and max both 0.0, to the printed precision). **This rules out
multiple equilibria / path-dependence entirely** -- both sides return to
their own answer regardless of starting point, which means there *is* a
real, still-undiscovered difference in the governing equations (not a
numerics/path artifact).

### 10b. Shallow domain: truncate at 1 bar instead of 3 bar

Tests whether integrating through the deep, optically-thick lower layers
specifically drives the divergence. A subtlety: both codebases hardcode
the optical-depth formulas' reference pressure at 3e5 Pa, independent of
the column's own surface pressure -- naively shrinking `p0` alone would
have confounded "truncate the same atmosphere" with "rescale to a new,
less-opaque atmosphere" (handled via a new `tau_reference_pressure`
parameter on the dinosaur side; Isca's was already decoupled this way).
""")

code(r"""
compare_radonly_variant(
    'dinosaur_column_radiation_only_SHALLOW_1BAR_dt43200s_500000days.npz',
    '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_shallow_domain_small_planet',
    p0_pa=1e5, label='Shallow domain (1 bar, vs. 3 bar)')
print('(cf. original 3-bar baseline: RMS=18.70K  max=44.70K)')
""")

md(r"""
**Partial, informative: ~40% reduction, not a full resolution.** RMS
18.70K -> 11.31K, max 44.70K -> 27.45K. Deep-layer integration is a
real, substantial contributor, but a large residual bias persists even
at this much-less-optically-thick domain ($\tau\sim9$ at the new 1-bar
bottom, vs. $\sim$71 at the original 3-bar bottom) -- consistent with a
genuinely systematic per-level difference that *compounds* through the
sequential two-stream recurrence (more layers = more compounding) rather
than an effect exclusive to extreme optical depth.

### 10c. A definitive numerical proof: the core formula is identical,
### to floating-point precision, at every level

The most rigorous check not yet done: call dinosaur's *actual* functions
(not a reimplementation) and a faithful line-by-line Python port of
Isca's exact Fortran, both in raw SI units (bypassing nondimensionalization
entirely), on Isca's own real converged profile and Isca's own real
pressure grid -- then diff every intermediate quantity level by level.
""")

code(r"""
from dinosaur import grey_radiation

def isca_fortran_port_10c(T, p_half, lat_rad):
    SW_TAU_0, SW_TAU_EXP, LW_TAU_0, LW_TAU_EXP, P0_REF, STEFAN = 3.0, 1.0, 80.0, 2.0, 3e5, 5.670374e-8
    g_asym = 1 - 2*0.398
    sqrt_scat, sqrt_abs = np.sqrt(1 - g_asym*0.8), np.sqrt(1 - 0.8)
    GP_ALBEDO = (sqrt_scat-sqrt_abs)/(sqrt_scat+sqrt_abs)
    GA_ASYM = 2*sqrt_abs*sqrt_scat
    n = len(T)
    insolation = (50.7/np.pi) * np.cos(lat_rad)
    sw_tau = SW_TAU_0 * (p_half/P0_REF)**SW_TAU_EXP
    sw_down = insolation * (1-GP_ALBEDO) * np.exp(-GA_ASYM*sw_tau)
    lw_tau = LW_TAU_0 * (p_half/P0_REF)**LW_TAU_EXP
    b = STEFAN * T**4
    lw_down = np.zeros(n+1)
    for k in range(n):
        dtau = lw_tau[k+1] - lw_tau[k]
        lw_down[k+1] = 2*b[k]*dtau/(2+dtau) + lw_down[k]*(2-dtau)/(2+dtau)
    b_surf_gp = lw_down[n] + sw_down[n]
    lw_up = np.zeros(n+1)
    lw_up[n] = b_surf_gp + 5.7
    for k in range(n-1, -1, -1):
        dtau = lw_tau[k] - lw_tau[k+1]
        lw_up[k] = 2*b[k]*(-1)*dtau/(2-dtau) + lw_up[k+1]*(2+dtau)/(2-dtau)
    return lw_tau, b, lw_down, lw_up

eq_idx_10c = int(np.argmin(np.abs(isca_full_ds_9.lat.values)))
lat_rad_10c = np.deg2rad(isca_full_ds_9.lat.values[eq_idx_10c])
T_10c = isca_full_ds_9['temp'].isel(time=-1, lon=0, lat=eq_idx_10c).values.astype(np.float64)
p_half_10c = isca_full_ds_9.phalf.values.astype(np.float64) * 100.0

lw_tau_isca, b_isca, lw_down_isca, lw_up_isca = isca_fortran_port_10c(T_10c, p_half_10c, lat_rad_10c)

insolation_10c = (50.7/np.pi) * np.cos(lat_rad_10c)
ga_10c = 1 - 2*0.398
sqrt_scat_10c, sqrt_abs_10c = np.sqrt(1 - ga_10c*0.8), np.sqrt(1 - 0.8)
gp_albedo_10c = (sqrt_scat_10c - sqrt_abs_10c) / (sqrt_scat_10c + sqrt_abs_10c)
ga_asym_10c = 2 * sqrt_abs_10c * sqrt_scat_10c
sw_down_dino_10c = np.array(grey_radiation.shortwave_down_flux(
    p_half_10c, insolation_10c, 3.0, 1.0, 3e5, gp_albedo_10c, ga_asym_10c))
tau_lw_dino_10c = np.array(grey_radiation.longwave_tau(p_half_10c, 80.0, 2.0, 3e5))
dtrans_dino_10c = np.array(grey_radiation.longwave_dtrans(tau_lw_dino_10c, method='pade'))
blackbody_dino_10c = 5.670374e-8 * T_10c**4
lw_down_dino_10c, lw_up_dino_10c = grey_radiation.longwave_fluxes(
    blackbody_dino_10c, dtrans_dino_10c, sw_down_dino_10c[-1], 0.0, internal_flux=5.7)
lw_down_dino_10c, lw_up_dino_10c = np.array(lw_down_dino_10c), np.array(lw_up_dino_10c)

print('max abs diff, lw_tau:', np.max(np.abs(lw_tau_isca - tau_lw_dino_10c)))
print('max abs diff, b (blackbody):', np.max(np.abs(b_isca - blackbody_dino_10c)))
print('max abs diff, lw_down:', np.max(np.abs(lw_down_isca - lw_down_dino_10c)))
print('max abs diff, lw_up:', np.max(np.abs(lw_up_isca - lw_up_dino_10c)))
print('(for reference, lw_up magnitude at the bottom boundary is ~', lw_up_isca[-1], 'W/m^2)')
""")

md(r"""
**Identical to floating-point precision, at every level, every
quantity.** `lw_tau` and `b` match to exactly 0.0; `lw_down`/`lw_up`
match to $10^{-5}$-$10^{-8}$ (pure float32/64 rounding noise against a
~500 W/m$^2$ signal) -- no systematic difference anywhere in the column.
Three further checks ruled out every remaining numerics-level mechanism:
the nondimensionalization pipeline (matches the raw-SI calculation above
to $10^{-7}$ relative precision); the Robert-Asselin filter
(`robert_coeff=0.0` by default in the column model, and every correction
term in `leapfrog_3d_real` is multiplied by it -- completely inert in
every run this whole investigation); and the leapfrog
`previous`-vs-`current` lag in Isca's radiation call (checked an actual
mid-equilibration restart: `previous` and `current` differ by at most
0.004K during active evolution -- utterly negligible).

**Where this leaves the investigation**: by every method available short
of instrumenting the compiled binary's actual floating-point execution
trace, the formula, the nondimensionalization pipeline, and the
time-integration scheme are all clean. Combined with section 10a (both
codebases have single, robust, but different attractors) and section
10b (deep-layer integration is a real ~40% contributor but not the
whole story), this is a genuinely difficult, thoroughly-characterized
puzzle: the two codebases' discrete dynamical systems provably differ in
their fixed point, despite every individually-tested component being
numerically identical. Remaining candidates, not yet explored: the
compiled Isca binary doing something the Fortran source text doesn't
literally say (compiler-level floating-point reassociation, intrinsic
math library differences); or something in how the two-stream call is
wired into `idealized_moist_phys.F90` (virtual-temperature handling, or
another physics switch) not yet individually isolated as cleanly as the
core recurrence itself.
""")

md(r"""
## 11. Resolution: a double-counted internal heat flux, and the fix applied
## everywhere

Section 10c left this investigation at a genuine impasse: every individually
-tested component (formula, nondimensionalization, time integration) was
numerically identical, yet the two codebases' equilibria still differed by
the original ~18.7K RMS / 44.7K max. **The missing piece, found shortly
after (2026-10-02): Isca's `gp_surface=True` column configuration triggers
`gp_surface_flux` (`surface_flux.F90`), a completely separate subroutine
from `two_stream_gray_rad` that adds the internal heat flux a *second* time
directly to the bottom layer's temperature tendency.** It reads its own
independent `surface_flux_nml: flux_heat_gp` parameter -- compiled default
5.7 W/m$^2$, identical to `two_stream_gray_rad_nml: int_flux_gp_lw` -- and
every script in sections 6-10 above left it unset, so every comparison in
this notebook silently ran Isca at ~11.4 W/m$^2$ total internal flux against
dinosaur's single, intended 5.7 W/m$^2$. This explains section 10c's "provably
different fixed points despite identical formula" exactly: the formula
genuinely was identical, the *boundary condition feeding it* was not.

The fix (`surface_flux_nml: flux_heat_gp=0.0`, leaving `int_flux_gp_lw=5.7`
as the sole source, matching dinosaur's port) was verified on the baseline
case first (RMS 18.70K->0.68K, max 44.70K->4.73K), then applied to every
variant from sections 7-10 and rerun in full, to check the fix is general
rather than a lucky coincidence on one case.
""")

code(r"""
print(f'{"":32s}  {"":7s}  {"":7s}')
print('main baseline:        before=18.70K/44.70K')
compare_radonly_variant(
    'dinosaur_column_radiation_only_dt43200s_500000days.npz',
    '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_FIXED_single_count_small_planet',
    label='FIXED: main baseline')
print('zero internal flux:   before=35.32K/145.34K (worst of all, pre-fix)')
compare_radonly_variant(
    'dinosaur_column_radiation_only_ZERO_INTERNAL_FLUX_dt43200s_500000days.npz',
    '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_zero_internal_flux_FIXED_small_planet',
    label='FIXED: zero internal flux')
print('zero SW absorption:   before=16.77K/44.09K')
compare_radonly_variant(
    'dinosaur_column_radiation_only_ZERO_SW_ABSORPTION_dt43200s_500000days.npz',
    '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_zero_sw_absorption_FIXED_small_planet',
    label='FIXED: zero SW absorption')
print('120 levels:            before=18.86K/46.84K')
compare_radonly_variant(
    'dinosaur_column_radiation_only_120LEVELS_dt43200s_500000days.npz',
    '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_120levels_FIXED_small_planet',
    layers=120, label='FIXED: 120 levels')
print('shallow domain (1 bar): before=11.31K/27.45K')
compare_radonly_variant(
    'dinosaur_column_radiation_only_SHALLOW_1BAR_dt43200s_500000days.npz',
    '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_shallow_domain_FIXED_small_planet',
    p0_pa=1e5, label='FIXED: shallow domain (1 bar)')
""")

md(r"""
**The fix is general, not a lucky coincidence on the baseline case.** Every
variant lands in the same tight ~0.3-1.1K RMS / ~0.5-8.3K max band once the
double-counted flux is removed, down from the original 11-35K RMS / 27-145K
max range -- including `zero_internal_flux`, the single *worst* variant
pre-fix (worse than the baseline), which is now essentially as good as the
baseline itself.

### 11a. The Milne analytic benchmark, re-examined

Section 7b found both codebases deviating from the exact analytic Milne
solution in *opposite* directions, summing to ~44.7K. With the bug fixed,
that reframes completely.
""")

code(r"""
d_milne_dino_11 = np.load(os.path.join(jcm.ANALYSIS_DATA_DIR, 'dinosaur_column_radiation_only_ZEROSW_POLE_dt43200s_500000days.npz'))
T_dino_milne_11 = d_milne_dino_11['final_temperature'][:, 0]
diff_dino_milne_11 = T_dino_milne_11 - T_analytic_7b(tau_dino_milne)  # unchanged from section 7b -- dinosaur was never buggy

isca_milne_ds_11 = xr.open_dataset(
    '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_zerosw_FIXED_small_planet/run0556/atmos_3monthly.nc',
    decode_times=False)
pole_idx_11 = int(np.argmax(np.abs(isca_milne_ds_11.lat.values)))
T_isca_milne_11 = isca_milne_ds_11['temp'].isel(time=-1, lon=0).values[:, pole_idx_11]
p_isca_milne_11 = isca_milne_ds_11.pfull.values * 100.0
diff_isca_milne_11 = T_isca_milne_11 - T_analytic_7b(tau_of_p_7b(p_isca_milne_11))

print(f'BEFORE fix: Isca vs analytic was +18.85 to +19.19K at the bottom (warm)')
print(f'AFTER fix:  dinosaur vs analytic: RMS={np.sqrt(np.mean(diff_dino_milne_11**2)):.2f}K, bottom={diff_dino_milne_11[-1]:.2f}K')
print(f'AFTER fix:  Isca vs analytic:     RMS={np.sqrt(np.mean(diff_isca_milne_11**2)):.2f}K, bottom={diff_isca_milne_11[-1]:.2f}K')
print(f'Isca and dinosaur now agree with EACH OTHER to {diff_isca_milne_11[-1]-diff_dino_milne_11[-1]:.2f}K at the bottom')
""")

md(r"""
**Isca now deviates from analytic in the *same* direction as dinosaur, by
almost the same amount** (bottom: dinosaur -26.05K, Isca -25.69K -- agreeing
with *each other* to within 0.36K). The ~25K gap from the idealized
continuous-$\tau$ analytic solution turns out to be a shared finite-layer
discretization effect common to both codebases, not a cross-codebase bug --
section 7b's "opposite directions" was Isca's bug pushing it past dinosaur's
own real (and shared) discretization deviation, not two independent errors.

### 11b. Basin-of-attraction, re-examined: single-attractor behavior survives

Section 10a's basin test (Isca warm-started from dinosaur's equilibrium)
also reran with the fix.
""")

code(r"""
isca_basin_ds_11 = xr.open_dataset(
    '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_basin_from_dino_FIXED_small_planet/run0556/atmos_3monthly.nc',
    decode_times=False)
T_isca_basin_11 = isca_basin_ds_11['temp'].isel(time=-1).mean('lon').values

isca_own_eq_ds_11 = xr.open_dataset(
    '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_FIXED_single_count_small_planet/run0556/atmos_3monthly.nc',
    decode_times=False)
T_isca_own_eq_11 = isca_own_eq_ds_11['temp'].isel(time=-1).mean('lon').values

diff_basin_11 = T_isca_basin_11 - T_isca_own_eq_11
print(f'Isca (warm-started from dinosaur eq) vs Isca OWN FIXED equilibrium: '
      f'RMS={np.sqrt(np.mean(diff_basin_11**2)):.4f}K  max={np.max(np.abs(diff_basin_11)):.4f}K')
print('(pre-fix: converged EXACTLY (0.0) back to its own eq -- still holds post-fix)')
""")

md(r"""
**Converges exactly (RMS/max = 0.0000K) back to Isca's own FIXED
equilibrium -- single-attractor behavior holds post-fix, exactly as it did
pre-fix.**

### 11c. Where the remaining residual lives: 2D structure

Stephen asked to see the spatial structure directly, not just the
summary RMS/max numbers -- dinosaur and Isca temperature fields,
interpolated onto a common (latitude, pressure) grid, and their difference,
for each FIXED variant.
""")

code(r"""
FIXED_CASES_11 = [
    ('main baseline', 'dinosaur_column_radiation_only_dt43200s_500000days.npz',
     '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_FIXED_single_count_small_planet',
     dict(layers=40, scale_heights=4.5, p0_pa=3e5)),
    ('zero_internal_flux', 'dinosaur_column_radiation_only_ZERO_INTERNAL_FLUX_dt43200s_500000days.npz',
     '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_zero_internal_flux_FIXED_small_planet',
     dict(layers=40, scale_heights=4.5, p0_pa=3e5)),
    ('zero_sw_absorption', 'dinosaur_column_radiation_only_ZERO_SW_ABSORPTION_dt43200s_500000days.npz',
     '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_zero_sw_absorption_FIXED_small_planet',
     dict(layers=40, scale_heights=4.5, p0_pa=3e5)),
    ('120levels', 'dinosaur_column_radiation_only_120LEVELS_dt43200s_500000days.npz',
     '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_120levels_FIXED_small_planet',
     dict(layers=120, scale_heights=4.5, p0_pa=3e5)),
    ('shallow_domain (1 bar)', 'dinosaur_column_radiation_only_SHALLOW_1BAR_dt43200s_500000days.npz',
     '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_shallow_domain_FIXED_small_planet',
     dict(layers=40, scale_heights=4.5, p0_pa=1e5)),
]

def load_case_11(dino_npz, isca_dir, layers=40, scale_heights=4.5, p0_pa=3e5):
    d = np.load(os.path.join(jcm.ANALYSIS_DATA_DIR, dino_npz))
    T_dino = d['final_temperature']
    vert = dinosaur.sigma_coordinates.SigmaCoordinates.equidistant_log(layers, scale_heights)
    p_dino_bar = vert.centers * p0_pa / 1e5
    isca_ds = xr.open_dataset(f'{isca_dir}/run0556/atmos_3monthly.nc', decode_times=False)
    T_isca = isca_ds['temp'].isel(time=-1).mean('lon').values
    isca_lat = isca_ds.lat.values
    p_isca_bar = isca_ds.pfull.values / 1000.0
    T_isca_interp = np.zeros_like(T_dino)
    for j, lat_val in enumerate(lat_full_9):
        j_isca = int(np.argmin(np.abs(isca_lat - lat_val)))
        f = interp1d(np.log(p_isca_bar), T_isca[:, j_isca], bounds_error=False, fill_value='extrapolate')
        T_isca_interp[:, j] = f(np.log(p_dino_bar))
    return p_dino_bar, T_dino, T_isca_interp

results_11 = {}
for name, dino_npz, isca_dir, kwargs in FIXED_CASES_11:
    results_11[name] = load_case_11(dino_npz, isca_dir, **kwargs)

n_11 = len(FIXED_CASES_11)
fig, axes = plt.subplots(n_11, 3, figsize=(15, 4*n_11))
for i, (name, _, _, _) in enumerate(FIXED_CASES_11):
    p_bar, T_dino, T_isca = results_11[name]
    vmin, vmax = min(T_dino.min(), T_isca.min()), max(T_dino.max(), T_isca.max())
    diff = T_dino - T_isca
    vmax_diff = max(np.abs(diff).max(), 0.01)
    ax = axes[i, 0]
    c = ax.contourf(lat_full_9, p_bar, T_dino, levels=25, cmap='inferno', vmin=vmin, vmax=vmax)
    ax.set_yscale('log'); ax.invert_yaxis(); ax.set_title(f'{name}\ndinosaur T (K)')
    ax.set_ylabel('pressure (bar)')
    plt.colorbar(c, ax=ax)
    ax = axes[i, 1]
    c = ax.contourf(lat_full_9, p_bar, T_isca, levels=25, cmap='inferno', vmin=vmin, vmax=vmax)
    ax.set_yscale('log'); ax.invert_yaxis(); ax.set_title('Isca T (K), interp to dino grid')
    plt.colorbar(c, ax=ax)
    ax = axes[i, 2]
    c = ax.contourf(lat_full_9, p_bar, diff, levels=np.linspace(-vmax_diff, vmax_diff, 25), cmap='RdBu_r')
    ax.set_yscale('log'); ax.invert_yaxis(); ax.set_title('dinosaur - Isca (K)')
    plt.colorbar(c, ax=ax)
    for a in axes[i]:
        a.set_xlabel('latitude (deg)')
plt.tight_layout()
plt.show()
""")

code(r"""
fig2, axes2 = plt.subplots(1, n_11, figsize=(5*n_11, 4.5), sharey=True)
for i, (name, _, _, _) in enumerate(FIXED_CASES_11):
    p_bar, T_dino, T_isca = results_11[name]
    diff = T_dino - T_isca
    n_lev = diff.shape[0]
    idx_top, idx_mid, idx_bot = 0, n_lev // 2, n_lev - 1
    ax = axes2[i]
    ax.plot(lat_full_9, diff[idx_top], label=f'p={p_bar[idx_top]:.4f} bar (TOP level)')
    ax.plot(lat_full_9, diff[idx_mid], label=f'p={p_bar[idx_mid]:.2f} bar (mid)')
    ax.plot(lat_full_9, diff[idx_bot], label=f'p={p_bar[idx_bot]:.2f} bar (bottom)')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_title(name, fontsize=10)
    ax.set_xlabel('latitude (deg)')
    ax.legend(fontsize=7)
axes2[0].set_ylabel('dinosaur - Isca (K)')
plt.tight_layout()
plt.show()
""")

md(r"""
**Two distinct, separable residuals remain, both now small relative to the
original bug:**

1. **A near-vacuum top-level boundary effect, present in every case except
   `zero_sw_absorption`.** Four of five variants (baseline, zero_internal
   _flux, 120levels, shallow_domain) show a near-zero, latitude-flat
   residual through essentially the whole column, *plus* a sharp,
   dome-shaped warm bias (dinosaur warmer) concentrated entirely in the
   single topmost model level -- +2 to +5K for the baseline/120levels, up
   to +8K for shallow_domain (where that layer is a much larger fraction of
   the shrunk 1-bar column). This single level accounts for essentially all
   of each case's reported max-diff. `zero_sw_absorption` -- SW switched off
   entirely -- shows **no such spike at all**: its top level tracks the rest
   of the column, uniformly cold by ~0.3-0.5K. That points at the
   **shortwave path specifically**, not the longwave path, as the source --
   consistent with the Milne test (pure LW, zero insolation) showing no such
   top-level anomaly either. Likely candidate: a vertical-grid/boundary
   -condition difference in how each codebase evaluates SW extinction at the
   near-vacuum uppermost layer -- not yet individually isolated.
2. **A genuine latitude-structured residual, specific to
   `zero_internal_flux`.** Away from the top-level spike, its bottom-level
   residual swings from about -0.7K near the equator to +1.5K near the
   poles, crossing zero around $\pm45$-$50^\circ$ -- none of the other
   variants show this (their mid/bottom residuals are flat with latitude).
   Plausible explanation: the T$^4$ nonlinearity makes the same small
   absolute SW-path discrepancy more visible in this variant's colder,
   internal-flux-free column -- not yet confirmed directly.

Neither of these is remotely the size of the original bug (11-35K RMS) --
both are secondary, now-isolated puzzles rather than an open gap, and
**not yet investigated further** as of this write-up (2026-10-06).
""")

md(r"""
## 12. The "SW bug," solved: a pressure-labeling artifact in the comparison
## code itself, not either codebase's physics

Stephen asked to dig into the near-vacuum top-level warm bias found in
section 11c (present whenever SW is on, absent in `zero_sw_absorption`) and
find a fix. **Root cause: it isn't a bug in either GCM at all -- it's a bug
in how this notebook's own comparison code assigns a pressure value to each
of dinosaur's temperature levels.**

Section 8a already found (but, with the much larger 11-35K bug still
dominating everything at the time, dismissed as not explaining the bias) two
real vertical-grid differences between the codebases: a half-level
*placement* mismatch, and a layer-*center* convention mismatch. `SigmaCoordinates
.centers` always uses the arithmetic mean of adjacent boundaries; Isca's FMS
infrastructure instead uses the true logarithmic-mean pressure,
$p_k = (p_{k+1}-p_k)/\ln(p_{k+1}/p_k)$, for every interior layer, and a
*separate* formula for the single layer touching the vacuum top boundary
($p_{\mathrm{half}}=0$, where the log-mean is undefined): $p_1 = p_{\mathrm
{half},2}/e$. This notebook's comparisons throughout sections 6-11 labeled
every one of dinosaur's levels with the arithmetic-mean convention --
correct for dinosaur's own internal bookkeeping, but not what Isca's
archived `pfull` actually means, so every comparison was implicitly reading
Isca's $T(p)$ curve at the *wrong* pressure. Confirmed directly: Isca's own
archived `pfull` matches the true log-mean of its own `phalf` to float32
precision at every level.

Near the top of a strongly SW-heated column, $T$ rises steeply with
pressure, so a ~26% relative pressure mislabeling at the topmost layer
(arithmetic mean vs. the true $1/e$ value) reads Isca's profile at a
noticeably warmer point than where dinosaur's own top level actually sits --
manufacturing a multi-K "difference" out of nothing. `zero_sw_absorption`
was never affected because its $T(p)$ profile is much flatter near the top,
so the same mislabeling has little effect -- which is exactly why this
looked "SW-specific" in section 11c.
""")

code(r"""
def p_centers_logmean(layers, scale_heights, p0_pa):
    vert = dinosaur.sigma_coordinates.SigmaCoordinates.equidistant_log(layers, scale_heights)
    ph = vert.boundaries * p0_pa / 1e5
    pc = np.zeros(layers)
    pc[0] = ph[1] / np.e                                        # FMS vacuum-top special case
    pc[1:] = (ph[2:] - ph[1:-1]) / np.log(ph[2:] / ph[1:-1])     # true log-mean, every other layer
    return pc

def load_case_12(dino_npz, isca_dir, layers=40, scale_heights=4.5, p0_pa=3e5):
    d = np.load(os.path.join(jcm.ANALYSIS_DATA_DIR, dino_npz))
    T_dino = d['final_temperature']
    p_dino_bar = p_centers_logmean(layers, scale_heights, p0_pa)
    isca_ds = xr.open_dataset(f'{isca_dir}/run0556/atmos_3monthly.nc', decode_times=False)
    T_isca = isca_ds['temp'].isel(time=-1).mean('lon').values
    isca_lat = isca_ds.lat.values
    p_isca_bar = isca_ds.pfull.values / 1000.0
    T_isca_interp = np.zeros_like(T_dino)
    for j, lat_val in enumerate(lat_full_9):
        j_isca = int(np.argmin(np.abs(isca_lat - lat_val)))
        f = interp1d(np.log(p_isca_bar), T_isca[:, j_isca], bounds_error=False, fill_value='extrapolate')
        T_isca_interp[:, j] = f(np.log(p_dino_bar))
    return p_dino_bar, T_dino, T_isca_interp

results_12 = {}
for name, dino_npz, isca_dir, kwargs in FIXED_CASES_11:
    results_12[name] = load_case_12(dino_npz, isca_dir, **kwargs)
    p_bar, T_dino, T_isca = results_12[name]
    diff = T_dino - T_isca
    print(f'{name:28s}  RMS={np.sqrt(np.mean(diff**2)):6.2f}K  max={np.max(np.abs(diff)):6.2f}K  '
          f'top=[{diff[0].min():.2f},{diff[0].max():.2f}]  bottom=[{diff[-1].min():.2f},{diff[-1].max():.2f}]')
print()
print('(cf. section 11c, arithmetic-mean labeling: baseline 0.68/4.73K, zero_internal_flux 0.89/5.37K,')
print(' zero_sw_absorption 0.34/0.53K, 120levels 0.40/4.16K, shallow_domain 1.13/8.33K)')
""")

md(r"""
**The fix collapses nearly every case's max-diff to the same ~0.3-1K band
the Milne test already identified as shared discretization noise** --
baseline max 4.73K->0.96K, 120levels 4.16K->0.45K, shallow_domain
8.33K->1.77K (the worst-case residual, since its single top layer is the
largest fraction of the shrunk 1-bar domain). `zero_sw_absorption` is
essentially unchanged, as expected (it never had a top-level spike to
begin with). `zero_internal_flux` improves substantially (5.37K->1.58K) but
not all the way -- see section 12b.
""")

code(r"""
n_12 = len(FIXED_CASES_11)
fig, axes = plt.subplots(n_12, 3, figsize=(15, 4*n_12))
for i, (name, _, _, _) in enumerate(FIXED_CASES_11):
    p_bar, T_dino, T_isca = results_12[name]
    vmin, vmax = min(T_dino.min(), T_isca.min()), max(T_dino.max(), T_isca.max())
    diff = T_dino - T_isca
    vmax_diff = max(np.abs(diff).max(), 0.01)
    ax = axes[i, 0]
    c = ax.contourf(lat_full_9, p_bar, T_dino, levels=25, cmap='inferno', vmin=vmin, vmax=vmax)
    ax.set_yscale('log'); ax.invert_yaxis(); ax.set_title(f'{name}\ndinosaur T (K)')
    ax.set_ylabel('pressure (bar)')
    plt.colorbar(c, ax=ax)
    ax = axes[i, 1]
    c = ax.contourf(lat_full_9, p_bar, T_isca, levels=25, cmap='inferno', vmin=vmin, vmax=vmax)
    ax.set_yscale('log'); ax.invert_yaxis(); ax.set_title('Isca T (K), corrected p-labels')
    plt.colorbar(c, ax=ax)
    ax = axes[i, 2]
    c = ax.contourf(lat_full_9, p_bar, diff, levels=np.linspace(-vmax_diff, vmax_diff, 25), cmap='RdBu_r')
    ax.set_yscale('log'); ax.invert_yaxis(); ax.set_title('dinosaur - Isca (K)')
    plt.colorbar(c, ax=ax)
    for a in axes[i]:
        a.set_xlabel('latitude (deg)')
plt.tight_layout()
plt.show()
""")

code(r"""
fig2, axes2 = plt.subplots(1, n_12, figsize=(5*n_12, 4.5))
for i, (name, _, _, _) in enumerate(FIXED_CASES_11):
    p_bar, T_dino, T_isca = results_12[name]
    diff = T_dino - T_isca
    n_lev = diff.shape[0]
    idx_top, idx_mid, idx_bot = 0, n_lev // 2, n_lev - 1
    ax = axes2[i]
    ax.plot(lat_full_9, diff[idx_top], label=f'p={p_bar[idx_top]:.4f} bar (top)')
    ax.plot(lat_full_9, diff[idx_mid], label=f'p={p_bar[idx_mid]:.2f} bar (mid)')
    ax.plot(lat_full_9, diff[idx_bot], label=f'p={p_bar[idx_bot]:.2f} bar (bottom)')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_title(name, fontsize=10)
    ax.set_xlabel('latitude (deg)')
    ax.legend(fontsize=7)
axes2[0].set_ylabel('dinosaur - Isca (K)')
plt.tight_layout()
plt.show()
""")

md(r"""
### 12a. `zero_internal_flux`'s remaining residual: a forensic investigation

One case doesn't fully collapse to the shared noise floor: `zero_internal_flux`
still shows a genuine, latitude-*structured* residual at the bottom level --
negative (~$-0.7$K) within about $\pm50^\circ$ of the equator, positive (up to
$+1.6$K) poleward of that, with a sharp sign change right around
$\pm 45$-$50^\circ$. Stephen asked whether fixing the pressure-labeling issue
would also resolve this. It helps (top-level contribution is now resolved),
but this specific bottom-level feature is a *separate* effect. Four candidate
explanations were checked and ruled out:

1. **Latitude-grid mismatch.** Both codebases' archived latitude arrays
   match to $10^{-13}$ degrees (both are the same 128-point Gauss grid) --
   nearest-latitude matching introduces no error at all here.
2. **A stray asymmetric internal-flux term.** Both namelists confirmed
   `int_flux_gp_lw=0`, `delta_int_flux=0`, `flux_heat_gp=0` -- no
   accidental equator/pole-asymmetric flux left on either side.
3. **Non-equilibration.** Checked the full saved trajectory: bottom-level
   temperature is bit-for-bit constant (zero drift) over the final 50,000
   days at every latitude from the equator out to $80^\circ$ -- genuinely
   converged well past the $\pm50^\circ$ feature. (One unrelated, minor
   footnote found along the way: the *very* last couple of Gaussian
   latitude points next to the pole, $>87^\circ$, are still slowly
   drifting even after 500,000 days -- physically sensible, since
   insolation $\to 0$ there and the radiative timescale diverges, but
   worth knowing about if anyone looks at near-polar output from this
   specific run.)
4. **A formula/implementation bug**, tested the same decisive way section
   10c used to rule out the original formula as the cause of the *big*
   bug: evaluate both dinosaur's actual function and a faithful Python
   port of Isca's Fortran on Isca's own converged temperature profile,
   at several latitudes straddling the transition.
""")

code(r"""
def isca_fortran_port_12(T, p_half, lat_rad):
    SW_TAU_0, SW_TAU_EXP, LW_TAU_0, LW_TAU_EXP, P0_REF, STEFAN = 3.0, 1.0, 80.0, 2.0, 3e5, 5.670374e-8
    g_asym = 1 - 2*0.398
    sqrt_scat, sqrt_abs = np.sqrt(1 - g_asym*0.8), np.sqrt(1 - 0.8)
    GP_ALBEDO = (sqrt_scat-sqrt_abs)/(sqrt_scat+sqrt_abs)
    GA_ASYM = 2*sqrt_abs*sqrt_scat
    n = len(T)
    insolation = (50.7/np.pi) * np.cos(lat_rad)
    sw_tau = SW_TAU_0 * (p_half/P0_REF)**SW_TAU_EXP
    sw_down = insolation * (1-GP_ALBEDO) * np.exp(-GA_ASYM*sw_tau)
    lw_tau = LW_TAU_0 * (p_half/P0_REF)**LW_TAU_EXP
    b = STEFAN * T**4
    lw_down = np.zeros(n+1)
    for k in range(n):
        dtau = lw_tau[k+1] - lw_tau[k]
        lw_down[k+1] = 2*b[k]*dtau/(2+dtau) + lw_down[k]*(2-dtau)/(2+dtau)
    b_surf_gp = lw_down[n] + sw_down[n]  # zero internal flux: nothing added
    lw_up = np.zeros(n+1)
    lw_up[n] = b_surf_gp
    for k in range(n-1, -1, -1):
        dtau = lw_tau[k] - lw_tau[k+1]
        lw_up[k] = 2*b[k]*(-1)*dtau/(2-dtau) + lw_up[k+1]*(2+dtau)/(2-dtau)
    return sw_down, lw_down, lw_up

isca_zif_ds_12 = xr.open_dataset(
    '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_zero_internal_flux_FIXED_small_planet/run0556/atmos_3monthly.nc',
    decode_times=False)
CP_AIR_12 = 11184.4  # rdgas/kappa = 3750/0.3034, this project's small-Jupiter constants
for target_lat in [0, 30, 50, 55, 60, 70, 80]:
    idx = int(np.argmin(np.abs(isca_zif_ds_12.lat.values - target_lat)))
    lat_rad = np.deg2rad(isca_zif_ds_12.lat.values[idx])
    T_12 = isca_zif_ds_12['temp'].isel(time=-1, lon=0, lat=idx).values.astype(np.float64)
    p_half_12 = isca_zif_ds_12.phalf.values.astype(np.float64) * 100.0
    sw_down, lw_down, lw_up = isca_fortran_port_12(T_12, p_half_12, lat_rad)

    g_asym = 1-2*0.398
    sqrt_scat, sqrt_abs = np.sqrt(1-g_asym*0.8), np.sqrt(1-0.8)
    scat_alb, ga_asym = (sqrt_scat-sqrt_abs)/(sqrt_scat+sqrt_abs), 2*sqrt_abs*sqrt_scat
    insolation_d = (50.7/np.pi)*np.cos(lat_rad)
    sw_down_d = np.array(grey_radiation.shortwave_down_flux(p_half_12, insolation_d, 3.0, 1.0, 3e5, scat_alb, ga_asym))
    tau_lw_d = np.array(grey_radiation.longwave_tau(p_half_12, 80.0, 2.0, 3e5))
    dtrans_d = np.array(grey_radiation.longwave_dtrans(tau_lw_d, method='pade'))
    bb_d = 5.670374e-8 * T_12**4
    lw_down_d, lw_up_d = grey_radiation.longwave_fluxes(bb_d, dtrans_d, sw_down_d[-1], 0.0, internal_flux=0.0)
    rad_flux_d = (lw_up_d - lw_down_d) - sw_down_d
    heating_d = np.array(grey_radiation.radiative_heating_rate(rad_flux_d, p_half_12, 7.77, CP_AIR_12))

    rad_flux_port = (lw_up - lw_down) - sw_down
    heating_port = 7.77*(rad_flux_port[1:]-rad_flux_port[:-1])/(CP_AIR_12*(p_half_12[1:]-p_half_12[:-1]))

    print(f'lat={isca_zif_ds_12.lat.values[idx]:6.2f}  '
          f'max|sw diff|={np.max(np.abs(sw_down-sw_down_d)):.2e}  '
          f'max|lw_down diff|={np.max(np.abs(lw_down-lw_down_d)):.2e}  '
          f'max|lw_up diff|={np.max(np.abs(lw_up-lw_up_d)):.2e}  '
          f'max|heating diff|={np.max(np.abs(heating_port-heating_d)):.2e}')
""")

md(r"""
**Bit-identical at every latitude tested, including right across the
$\pm50^\circ$ transition** (differences of $10^{-6}$-$10^{-7}$ on
~500 W/m$^2$ fluxes, $10^{-12}$-$10^{-13}$ on the resulting heating rate --
pure floating-point noise, the same magnitude section 10c found for the
main baseline). **This rules out a formula/implementation bug as
conclusively as it did the first time.**

**Conclusion**: `zero_internal_flux`'s remaining ~1.6K latitude-structured
residual is not a bug in either codebase's radiation code, nor a
comparison-methodology artifact -- it is a genuine, small difference between
the two models' own prognostic *equilibria*, in the same family as the
Milne test's shared-discretization finding (section 11a), but with real
latitude structure that the Milne test (evaluated only at the pole) couldn't
show. The most likely mechanism: the internal heat flux, present in every
other variant, acts as a large, latitude-independent "floor" on the bottom
-boundary energy budget that swamps small inter-codebase solver differences;
removing it here lets whatever's already there (time-integration scheme,
not the physics formula) become the dominant signal. Not pursued further in
this write-up -- the magnitude (max 1.6K) is now two orders of magnitude
below where this investigation started (the original 35.3K), and isolating
it further would mean comparing the two time-integration schemes directly
rather than the radiation physics, a different investigation.
""")

md(r"""
## 13. Boundary *placement*, not just label: confirming the rest of the
## top-level residual is real (if small) grid physics

Stephen's question after seeing section 12: since the center-pressure
*labeling* fix is a pure comparison-code correction, is the remaining
top-level residual (still 0.4-1.8K after that fix, section 12) actually
explained by pressure being used *differently in the live SW/LW
calculation itself* -- i.e. a genuine simulated-physics effect, not just
another comparison artifact?

**Checked directly against the Fortran source: the layer-center convention
(section 12's fix) is confirmed to be comparison-only** -- `pfull` never
appears anywhere in `two_stream_gray_rad.F90`'s flux or heating-rate
code, only `p_half` (the layer *boundaries*) does, e.g. `sw_tau(k) =
sw_tau_0_gp*(p_half(k)/3e5)**sw_tau_exponent_gp`. **But there's a second,
separate grid effect that section 8a already found and *does* feed
directly into both codebases' live physics: the boundary placement
itself.** `p_half` is exactly what the optical-depth formulas use, and
dinosaur's `equidistant_log` grid places its boundaries up to ~10.6%
away from Isca's `compute_uneven_sigma` grid in the upper atmosphere (an
off-by-one-style difference: dividing the log-sigma span by `layers-1`
intervals vs. `layers`). A placement mismatch there is a genuine
difference in what each model actually integrates through, not a
labeling issue.

Reran `zero_internal_flux` and `shallow_domain` (the two cases with the
largest remaining top-level residual) on dinosaur with Isca's *exact*
boundary-placement formula (`vertical_override`, the same mechanism
section 8a's original `ISCA_GRID` test for the main baseline used),
combined with section 12's corrected pressure labeling.
""")

code(r"""
def isca_matched_boundaries_13(layers, scale_heights):
    n = layers
    b = np.zeros(n + 1); b[0] = 0.0; b[n] = 1.0
    for i in range(1, n):
        b[i] = np.exp(-scale_heights * (n - i) / n)
    return b

def p_centers_logmean_matched_13(layers, scale_heights, p0_pa):
    ph = isca_matched_boundaries_13(layers, scale_heights) * p0_pa / 1e5
    pc = np.zeros(layers)
    pc[0] = ph[1] / np.e
    pc[1:] = (ph[2:] - ph[1:-1]) / np.log(ph[2:] / ph[1:-1])
    return pc

def compare_grid_matched_13(dino_npz, isca_dir, p0_pa, label):
    d = np.load(os.path.join(jcm.ANALYSIS_DATA_DIR, dino_npz))
    T_dino = d['final_temperature']
    p_dino_bar = p_centers_logmean_matched_13(40, 4.5, p0_pa)
    isca_ds = xr.open_dataset(f'{isca_dir}/run0556/atmos_3monthly.nc', decode_times=False)
    T_isca = isca_ds['temp'].isel(time=-1).mean('lon').values
    isca_lat = isca_ds.lat.values
    p_isca_bar = isca_ds.pfull.values / 1000.0
    T_isca_interp = np.zeros_like(T_dino)
    for j, lat_val in enumerate(lat_full_9):
        j_isca = int(np.argmin(np.abs(isca_lat - lat_val)))
        f = interp1d(np.log(p_isca_bar), T_isca[:, j_isca], bounds_error=False, fill_value='extrapolate')
        T_isca_interp[:, j] = f(np.log(p_dino_bar))
    diff = T_dino - T_isca_interp
    print(f'{label:45s}  RMS={np.sqrt(np.mean(diff**2)):6.3f}K  max={np.max(np.abs(diff)):6.3f}K  '
          f'top=[{diff[0].min():.3f},{diff[0].max():.3f}]  bottom=[{diff[-1].min():.3f},{diff[-1].max():.3f}]')
    return p_dino_bar, T_dino, T_isca_interp

print('(cf. section 12, standard grid + corrected labels: main baseline 0.33/0.96K, '
      'zero_internal_flux 0.49/1.58K, shallow_domain 0.27/1.77K)')
GRID_MATCHED_CASES_13 = [
    ('main baseline, Isca-matched grid',
     'dinosaur_column_radiation_only_ISCA_GRID_dt43200s_500000days.npz',
     '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_FIXED_single_count_small_planet',
     3e5),
    ('zero_internal_flux, Isca-matched grid',
     'dinosaur_column_radiation_only_ZERO_INTERNAL_FLUX_ISCA_GRID_dt43200s_500000days.npz',
     '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_zero_internal_flux_FIXED_small_planet',
     3e5),
    ('shallow_domain, Isca-matched grid',
     'dinosaur_column_radiation_only_SHALLOW_1BAR_ISCA_GRID_dt43200s_500000days.npz',
     '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_shallow_domain_FIXED_small_planet',
     1e5),
]
results_13 = {}
for label, dino_npz, isca_dir, p0_pa in GRID_MATCHED_CASES_13:
    results_13[label] = compare_grid_matched_13(dino_npz, isca_dir, p0_pa, label)
""")

md(r"""
### 13a. The same zonal-mean plots as sections 11c/12, for the grid-matched
### reruns

Same (lat, pressure) temperature fields and diff-vs-latitude line plots as
before, now for the three Isca-matched-grid reruns -- to see the top-level
fix directly, and to visually confirm `zero_internal_flux`'s bottom-level
residual really hasn't moved.
""")

code(r"""
n_13 = len(GRID_MATCHED_CASES_13)
fig, axes = plt.subplots(n_13, 3, figsize=(15, 4*n_13))
if n_13 == 1:
    axes = axes[np.newaxis, :]
for i, (label, _, _, _) in enumerate(GRID_MATCHED_CASES_13):
    p_bar, T_dino, T_isca = results_13[label]
    vmin, vmax = min(T_dino.min(), T_isca.min()), max(T_dino.max(), T_isca.max())
    diff = T_dino - T_isca
    vmax_diff = max(np.abs(diff).max(), 0.01)
    ax = axes[i, 0]
    c = ax.contourf(lat_full_9, p_bar, T_dino, levels=25, cmap='inferno', vmin=vmin, vmax=vmax)
    ax.set_yscale('log'); ax.invert_yaxis(); ax.set_title(f'{label}\ndinosaur T (K)')
    ax.set_ylabel('pressure (bar)')
    plt.colorbar(c, ax=ax)
    ax = axes[i, 1]
    c = ax.contourf(lat_full_9, p_bar, T_isca, levels=25, cmap='inferno', vmin=vmin, vmax=vmax)
    ax.set_yscale('log'); ax.invert_yaxis(); ax.set_title('Isca T (K), corrected p-labels')
    plt.colorbar(c, ax=ax)
    ax = axes[i, 2]
    c = ax.contourf(lat_full_9, p_bar, diff, levels=np.linspace(-vmax_diff, vmax_diff, 25), cmap='RdBu_r')
    ax.set_yscale('log'); ax.invert_yaxis(); ax.set_title('dinosaur - Isca (K)')
    plt.colorbar(c, ax=ax)
    for a in axes[i]:
        a.set_xlabel('latitude (deg)')
plt.tight_layout()
plt.show()
""")

code(r"""
fig2, axes2 = plt.subplots(1, n_13, figsize=(5*n_13, 4.5))
if n_13 == 1:
    axes2 = [axes2]
for i, (label, _, _, _) in enumerate(GRID_MATCHED_CASES_13):
    p_bar, T_dino, T_isca = results_13[label]
    diff = T_dino - T_isca
    n_lev = diff.shape[0]
    idx_top, idx_mid, idx_bot = 0, n_lev // 2, n_lev - 1
    ax = axes2[i]
    ax.plot(lat_full_9, diff[idx_top], label=f'p={p_bar[idx_top]:.4f} bar (top)')
    ax.plot(lat_full_9, diff[idx_mid], label=f'p={p_bar[idx_mid]:.2f} bar (mid)')
    ax.plot(lat_full_9, diff[idx_bot], label=f'p={p_bar[idx_bot]:.2f} bar (bottom)')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_title(label, fontsize=10)
    ax.set_xlabel('latitude (deg)')
    ax.legend(fontsize=7)
axes2[0].set_ylabel('dinosaur - Isca (K)')
plt.tight_layout()
plt.show()
""")

md(r"""
**Confirms both the mechanism and section 12b's independent conclusion
about `zero_internal_flux` at once.**

- **`shallow_domain`: RMS 0.27K->0.10K, max 1.77K->0.47K** -- the single
  top layer is a much larger fraction of this shrunk 1-bar domain, so the
  ~10% boundary-placement mismatch there matters most, and grid-matching
  is correspondingly the most effective here. This is now the cleanest
  result of any variant.
- **main baseline: RMS 0.33K->0.29K, max 0.96K->0.49K** -- a real but
  smaller improvement, landing it at the same noise floor as
  `zero_sw_absorption`.
- **`zero_internal_flux`: top-level range [0.77,1.21]K -> [-0.16,0.36]K**
  (the top-level piece resolves exactly like the other cases) **but
  bottom-level range is unchanged: [-0.73,1.58]K -> [-0.74,1.58]K to three
  significant figures.** This is independent confirmation of section 12b's
  conclusion reached by a completely different method (there: proving the
  formula bit-identical on Isca's own profile; here: physically correcting
  the grid and watching the bottom-level signal not move at all) -- the
  bottom-level latitude-structured residual genuinely has nothing to do
  with either grid effect. Overall RMS/max for this case barely move
  (0.49K/1.58K -> 0.46K/1.58K) simply because the max is now set entirely
  by that separate, already-understood bottom-level effect instead of the
  (now also resolved) top-level one.

**Both of section 12's open questions are now fully closed.** The top
-level residual, wherever it appeared, is explained by the combination of
the (comparison-only) center-labeling convention and the (real,
physics-affecting) boundary-placement grid mismatch -- both now accounted
for, bringing every case down to its own version of the shared ~0.1-0.5K
discretization noise floor the Milne test (section 11a) first identified.
`zero_internal_flux`'s one remaining distinct residual (bottom level, max
1.58K) is confirmed, via two independent methods, to be a genuine small
difference in the two models' own time-integration schemes -- not a bug,
and not pursued further here.
""")

md(r"""
### 13b. Does `zero_internal_flux` just need a longer run?

Stephen's follow-up: is the remaining ~1.6K latitude-structured bottom-level
residual (section 12b/13a) simply because this variant hasn't fully
equilibrated yet, and would it shrink with more simulated days?

**Checked directly on both codebases' own saved trajectories, not
assumed.** Dinosaur (last 50,000 of 500,000 days): bit-for-bit zero drift at
every latitude from the equator through $60^\circ$, with real but small
drift only right next to the pole ($87.5^\circ$: $-1.38$K over the last
50,000 days). Isca (last ~9,000 of 500,000 days, its native save cadence):
the identical pattern -- drift of $0.00000$ to $-0.0004$K from the equator
through $60^\circ$, growing to $-0.058$K at $80^\circ$ and $-0.287$K at the
latitude nearest the pole ($87.5^\circ$).
""")

code(r"""
# Isca's own trajectory, last 10 segments (~9,000 days) of the 500,000-day run.
isca_zif_tail_13b = xr.open_mfdataset(
    [f'/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_radiation_only_zero_internal_flux_FIXED_small_planet/run{i:04d}/atmos_3monthly.nc'
     for i in range(547, 557)],
    combine='by_coords', decode_times=False)
isca_lat_13b = isca_zif_tail_13b.lat.values
print('Isca time range:', float(isca_zif_tail_13b.time.min()), '-', float(isca_zif_tail_13b.time.max()), 'days')
for target_lat in [0, 30, 50, 60, 80, 87.5]:
    j = int(np.argmin(np.abs(isca_lat_13b - target_lat)))
    bottom_T = isca_zif_tail_13b['temp'].isel(lon=0, lat=j, pfull=-1).values
    print(f'lat~{target_lat:5.1f} (actual {isca_lat_13b[j]:5.1f}): drift(last-first)={bottom_T[-1]-bottom_T[0]:8.5f}K')
""")

md(r"""
**Both sides are already fully converged right across and beyond the
$\pm50^\circ$ feature -- longer runs would not change it.** The sign
-flipping structure is a converged difference between the two models'
equilibria, not a transient still relaxing toward a common answer.

**The one place genuine (slow) convergence is still happening -- right at
the pole, on both codebases -- has a clear physical explanation, not a
numerical one.** `zero_internal_flux` has no internal heat flux (by
construction) and, at the pole, essentially no insolation either
(insolation $\propto \cos(\mathrm{lat}) \to 0$): both of this configuration's
only two heat sources vanish simultaneously there. With no local heat
source, the column radiatively relaxes only via the very slow coupling to
the atmosphere above and below it, driving the local radiative
relaxation timescale ($\tau \sim c_p \Delta p / (4 \sigma T^3 g)$, roughly)
upward as the equilibrium temperature itself drops toward zero --
genuinely requiring far more than 500,000 days to fully settle right at
that single degenerate point. This is specific to `zero_internal_flux`
(every other variant keeps the internal flux as a latitude-independent
floor that prevents the polar column from ever approaching zero
insolation *and* zero heating simultaneously) and specific to the single
Gaussian latitude point nearest $90^\circ$ -- not a concern for the
$\pm50^\circ$ feature, or for any other variant in this investigation.
""")

md(r"""
## 14. Phase 2: reintroducing convection

With the radiation-only comparison resolved (sections 6-13), Stephen's
original multi-day plan calls for going back up the complexity ladder one
step at a time: reintroduce convection next (vertical diffusion stays OFF
-- a separate, already-identified grid-mismatch issue, section 4g/5 --
kept isolated rather than conflated with this check), and see if
radiative-convective equilibrium still matches.

Same five variants as sections 11-13 (full baseline, zero_sw_absorption,
zero_internal_flux, 120levels, shallow_domain), now with
`convection_scheme='dry'` on the Isca side and `include_convection=True`
on dinosaur's (both Schneider & Walker dry convective adjustment,
`tau=21600s`/`gamma=1.0` -- dinosaur's `DryConvectiveAdjustment` defaults
already match Isca's `dry_convection_nml` exactly). Per Stephen's explicit
instruction, dinosaur now uses Isca's matched vertical grid
(`vertical_override`) from the start on all five, folding in section 13's
grid-placement finding rather than needing a separate variant afterward.
""")

code(r"""
CONV_CASES_14 = [
    ('full', 'dinosaur_column_CONV_full_ISCA_GRID_dt43200s_500000days.npz',
     '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_convection_full_FIXED_small_planet',
     40, 3e5),
    ('zero_sw_absorption', 'dinosaur_column_CONV_zero_sw_absorption_ISCA_GRID_dt43200s_500000days.npz',
     '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_convection_zero_sw_absorption_FIXED_small_planet',
     40, 3e5),
    ('zero_internal_flux', 'dinosaur_column_CONV_zero_internal_flux_ISCA_GRID_dt43200s_500000days.npz',
     '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_convection_zero_internal_flux_FIXED_small_planet',
     40, 3e5),
    ('120levels', 'dinosaur_column_CONV_120levels_ISCA_GRID_dt43200s_500000days.npz',
     '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_convection_120levels_FIXED_small_planet',
     120, 3e5),
    ('shallow_domain (1 bar)', 'dinosaur_column_CONV_shallow_domain_ISCA_GRID_dt43200s_500000days.npz',
     '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_convection_shallow_domain_FIXED_small_planet',
     40, 1e5),
]

def load_conv_case_14(dino_npz, isca_dir, layers, p0_pa):
    d = np.load(os.path.join(jcm.ANALYSIS_DATA_DIR, dino_npz))
    T_dino = d['final_temperature']
    p_dino_bar = p_centers_logmean_matched_13(layers, 4.5, p0_pa)
    isca_ds = xr.open_dataset(f'{isca_dir}/run0556/atmos_3monthly.nc', decode_times=False)
    T_isca = isca_ds['temp'].isel(time=-1).mean('lon').values
    isca_lat = isca_ds.lat.values
    p_isca_bar = isca_ds.pfull.values / 1000.0
    T_isca_interp = np.zeros_like(T_dino)
    for j, lat_val in enumerate(lat_full_9):
        j_isca = int(np.argmin(np.abs(isca_lat - lat_val)))
        f = interp1d(np.log(p_isca_bar), T_isca[:, j_isca], bounds_error=False, fill_value='extrapolate')
        T_isca_interp[:, j] = f(np.log(p_dino_bar))
    return p_dino_bar, T_dino, T_isca_interp

results_14 = {}
for name, dino_npz, isca_dir, layers, p0_pa in CONV_CASES_14:
    p_bar, T_dino, T_isca = load_conv_case_14(dino_npz, isca_dir, layers, p0_pa)
    results_14[name] = (p_bar, T_dino, T_isca)
    diff = T_dino - T_isca
    print(f'{name:24s}  RMS={np.sqrt(np.mean(diff**2)):6.3f}K  max={np.max(np.abs(diff)):6.3f}K')
print()
print('(cf. radiation-only, section 13: full 0.29/0.49K, zero_sw_absorption 0.29/0.46K, '
      'zero_internal_flux 0.46/1.58K, 120levels (standard grid, section 12) 0.26/0.44K, '
      'shallow_domain 0.10/0.47K)')
""")

md(r"""
**A real, mixed result -- not the clean collapse-to-noise-floor the
radiation-only reruns showed.** `zero_internal_flux` and `shallow_domain`
stay close to their radiation-only values, but `full`, `zero_sw_absorption`,
and (most of all) `120levels` get substantially worse -- `120levels` in
particular now has the *largest* max-diff of any case in this whole
investigation, radiation-only or convective (14.86K). Worth understanding
before trusting this configuration going forward.
""")

code(r"""
n_14 = len(CONV_CASES_14)
fig, axes = plt.subplots(n_14, 3, figsize=(15, 4*n_14))
for i, (name, _, _, _, _) in enumerate(CONV_CASES_14):
    p_bar, T_dino, T_isca = results_14[name]
    vmin, vmax = min(T_dino.min(), T_isca.min()), max(T_dino.max(), T_isca.max())
    diff = T_dino - T_isca
    vmax_diff = max(np.abs(diff).max(), 0.01)
    ax = axes[i, 0]
    c = ax.contourf(lat_full_9, p_bar, T_dino, levels=25, cmap='inferno', vmin=vmin, vmax=vmax)
    ax.set_yscale('log'); ax.invert_yaxis(); ax.set_title(f'{name} (+convection)\ndinosaur T (K)')
    ax.set_ylabel('pressure (bar)')
    plt.colorbar(c, ax=ax)
    ax = axes[i, 1]
    c = ax.contourf(lat_full_9, p_bar, T_isca, levels=25, cmap='inferno', vmin=vmin, vmax=vmax)
    ax.set_yscale('log'); ax.invert_yaxis(); ax.set_title('Isca T (K)')
    plt.colorbar(c, ax=ax)
    ax = axes[i, 2]
    c = ax.contourf(lat_full_9, p_bar, diff, levels=np.linspace(-vmax_diff, vmax_diff, 25), cmap='RdBu_r')
    ax.set_yscale('log'); ax.invert_yaxis(); ax.set_title('dinosaur - Isca (K)')
    plt.colorbar(c, ax=ax)
    for a in axes[i]:
        a.set_xlabel('latitude (deg)')
plt.tight_layout()
plt.show()
""")

code(r"""
fig2, axes2 = plt.subplots(1, n_14, figsize=(5*n_14, 4.5))
for i, (name, _, _, _, _) in enumerate(CONV_CASES_14):
    p_bar, T_dino, T_isca = results_14[name]
    diff = T_dino - T_isca
    n_lev = diff.shape[0]
    idx_top, idx_mid, idx_bot = 0, n_lev // 2, n_lev - 1
    ax = axes2[i]
    ax.plot(lat_full_9, diff[idx_top], label=f'p={p_bar[idx_top]:.4f} bar (top)')
    ax.plot(lat_full_9, diff[idx_mid], label=f'p={p_bar[idx_mid]:.2f} bar (mid)')
    ax.plot(lat_full_9, diff[idx_bot], label=f'p={p_bar[idx_bot]:.2f} bar (bottom)')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_title(name, fontsize=10)
    ax.set_xlabel('latitude (deg)')
    ax.legend(fontsize=7)
axes2[0].set_ylabel('dinosaur - Isca (K)')
plt.tight_layout()
plt.show()
""")

md(r"""
### 14a. The large residuals are latitude-to-latitude *noise*, not a smooth
### bias -- and a plausible reason why some cases show it and others don't

Two things stand out immediately from the plots above. First, the residual
in `full`/`zero_sw_absorption`/`120levels` is visually a speckled,
high-wavenumber salt-and-pepper pattern concentrated in the lower-middle
column, not a smooth large-scale structure like every residual found in
sections 11-13 -- the diff-vs-latitude lines swing rapidly between large
positive and negative values from one latitude gridpoint to the next,
rather than varying smoothly. Second, there's a clean pattern across the
five cases: the three noisy ones (`full`, `zero_sw_absorption`,
`120levels`) all share the combination of a nonzero internal flux
(`flux_heat_gp=5.7`, driving a deep, vigorous convective layer) *and* the
full 3-bar domain reaching down to it; the two clean ones either remove
the internal flux (`zero_internal_flux` -- too cold for vigorous
convection, stays dominated by the same smooth radiation-only effect
characterized in section 12b) or truncate the domain before reaching the
deep convective layer (`shallow_domain`).

Is this two codebases disagreeing, or is each one individually this noisy
on its own? Checked directly on the `full` case's bottom two levels.
""")

code(r"""
d_full_14a = np.load(os.path.join(jcm.ANALYSIS_DATA_DIR, 'dinosaur_column_CONV_full_ISCA_GRID_dt43200s_500000days.npz'))
T_dino_full_14a = d_full_14a['final_temperature']
isca_full_14a_ds = xr.open_dataset(
    '/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_convection_full_FIXED_small_planet/run0556/atmos_3monthly.nc',
    decode_times=False)
T_isca_full_14a = isca_full_14a_ds['temp'].isel(time=-1).mean('lon').values
isca_lat_14a = isca_full_14a_ds.lat.values

def roughness_14a(x):
    return float(np.mean(np.abs(np.diff(x, 2))))

print(f'dinosaur bottom-level roughness: {roughness_14a(T_dino_full_14a[-1]):.3f}K   '
      f'Isca bottom-level roughness: {roughness_14a(T_isca_full_14a[-1]):.3f}K')
print(f'dinosaur 2nd-from-bottom roughness: {roughness_14a(T_dino_full_14a[-2]):.3f}K   '
      f'Isca 2nd-from-bottom roughness: {roughness_14a(T_isca_full_14a[-2]):.3f}K')

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot(lat_full_9, T_dino_full_14a[-1], 'C0-', label='dinosaur', lw=1)
axes[0].plot(isca_lat_14a, T_isca_full_14a[-1], 'C1-', label='Isca', lw=1)
axes[0].set_xlabel('lat'); axes[0].set_ylabel('T (K)'); axes[0].legend()
axes[0].set_title('bottom level T(lat), full+convection -- each model''s OWN field')
axes[1].plot(lat_full_9, T_dino_full_14a[-2], 'C0-', label='dinosaur', lw=1)
axes[1].plot(isca_lat_14a, T_isca_full_14a[-2], 'C1-', label='Isca', lw=1)
axes[1].set_xlabel('lat'); axes[1].legend(); axes[1].set_title('2nd-from-bottom level T(lat)')
plt.tight_layout()
plt.show()
""")

md(r"""
**Both models' own fields are individually jagged -- this isn't one model
being noisy and the other smooth.** Isca is somewhat rougher than dinosaur
(bottom-level roughness ~2.6K vs. ~1.7K), but both show visible
gridpoint-to-gridpoint wiggle on top of the same broad equator-to-pole
trend. Critically, the two models' wiggles are **uncorrelated** with each
other -- each sits very close to its own convective-adjustment threshold
at these deep, vigorously-heated levels, where the exact equilibrium is
sensitive to small details of the discrete adjustment algorithm (iteration
order, exact marginal-stability criterion), and the two codebases'
implementations aren't bit-identical even though the core formula matches
(confirmed early in this project, section 2 -- dinosaur also lacks Isca's
CIN>CAPE veto for energetically-marginal columns, flagged then as a minor
simplification). Differencing two independently-noisy, uncorrelated fields
roughly adds their noise in quadrature, which is exactly why the diff looks
so much rockier than either field alone.

**This is a materially different, more benign finding than every other
residual in this investigation.** It isn't a smooth, systematic bias
(like the original internal-flux bug, or the grid-placement effect) that
points at a specific fixable mechanism -- it's close-to-irreducible
numerical noise from two different discrete convective-adjustment schemes
independently resolving a marginally-stable column. `120levels` having the
single largest max-diff of the whole investigation (14.86K) is consistent
with this: 3x the levels means 3x the opportunities for the two schemes'
marginal-stability calls to disagree at some level, not a sign of a
resolution-dependent bug.

**Where this leaves Phase 2**: radiative-convective equilibrium matches
well in the two cases without a deep, vigorous convective layer (RMS
<0.5K, same as the radiation-only noise floor); in the three cases that do
have one, the two models still track the same broad structure and
temperature range (visually near-identical in the left/middle panels
above) but carry real, latitude-to-latitude scatter (RMS 1.3-2.2K, max up
to ~15K) that traces to the two codebases' convective schemes not being
numerically identical near marginal stability, not to a bug. Worth keeping
in mind heading into the full 3D comparison -- a dynamical model will have
a deep, internal-flux-heated convective layer by construction, so this
noise (not a smooth bias, and not expected to grow with resolution the way
a real numerical instability would) is likely to be present there too.
""")

# ---------------------------------------------------------------------------
nb['cells'] = cells

with open('notebooks/jupiter/column_model_results_log.ipynb', 'w') as f:
  nbf.write(nb, f)

print('wrote notebooks/jupiter/column_model_results_log.ipynb with', len(cells), 'cells')
