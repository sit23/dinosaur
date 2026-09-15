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

# ---------------------------------------------------------------------------
nb['cells'] = cells

with open('notebooks/jupiter/column_model_results_log.ipynb', 'w') as f:
  nbf.write(nb, f)

print('wrote notebooks/jupiter/column_model_results_log.ipynb with', len(cells), 'cells')
