"""
Builds notebooks/jupiter/timestep_sensitivity_investigation.ipynb from
scratch via nbformat -- a standalone investigation notebook, split out from
gfortran_intel_comparison.ipynb, per Stephen's request (2026-09-10).

Context: gfortran_intel_comparison.ipynb established that Isca's
giant-planet grey-radiation trip-test case (T42, the resolution the real
CI trip_test machinery actually uses) blows up under gfortran at day 76
but not under Intel (clean to day 950) at the namelist's default
dt_atmos=1800s. This notebook tests Stephen's "knife edge" hypothesis:
that this is a genuine numerical-stability-margin difference (gfortran
and Intel are both close to the same underlying chaotic instability
threshold, gfortran just the wrong side of it at this timestep) rather
than a gfortran-specific bug -- by halving/doubling dt_atmos on both
toolchains, and then checking that gfortran/Intel agreement at the
stabilizing smaller timestep is a genuine PHYSICAL-FIELD agreement (not
just "neither happened to crash") at both T42 and T213.

Run: python3 build_timestep_sensitivity_investigation.py (dino or
isca_analysis env, needs xarray + matplotlib), then execute the notebook
to populate outputs.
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
# Timestep sensitivity: is the gfortran giant-planet crash a knife edge?

Standalone investigation, split out from `gfortran_intel_comparison.ipynb`
(which found gfortran-specific instability in Isca's giant-planet
grey-radiation configuration, plus a separate, unrelated, compiler
-independent bug in `vert_advection.F90`'s Courant-number-safety-check
logic). This notebook asks a different question: **is the gfortran/Intel
divergence a genuine numerical-stability-margin ("knife edge") effect, or
a gfortran-specific bug?**

Stephen's proposed test: keep everything else fixed and vary `dt_atmos`
alone on both toolchains. If gfortran becomes *much* more stable with a
smaller (more numerically conservative) timestep, and Intel eventually
becomes unstable too with a large enough timestep, that supports a shared
stability-margin effect -- gfortran and Intel are both close to the same
underlying threshold, gfortran's build (with its own rounding/vectorization
choices) just sits closer to (or past) it at the default timestep.

Critically, Stephen also asked for something the crash/no-crash comparison
alone can't show: **do gfortran and Intel actually agree on the physical
fields** at the stabilizing timestep, at both T42 (the trip_test CI
resolution) and T213 (the giant-planet test case's own native resolution)?
Two toolchains could both stay numerically stable while still drifting
into different physical states -- non-crashing isn't the same as agreeing.
""")

code(r"""
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

plt.rcParams['figure.dpi'] = 100


def load_run(base_dir, exp, n_runs, start=1):
    files = [f'{base_dir}/{exp}/run{i:04d}/atmos_daily.nc' for i in range(start, start + n_runs)]
    return xr.open_mfdataset(files, decode_times=False, combine='nested', concat_dim='time')


def ke_proxy(ds):
    return (0.5 * (ds['ucomp']**2 + ds['vcomp']**2)).mean(('lon', 'lat', 'pfull')).compute().values


def max_u(ds):
    return np.abs(ds['ucomp']).max(('lon', 'lat', 'pfull')).compute().values


def zonal_mean_field_comparison(gf, it, day_index, title_prefix):
    # Raw fields + difference, u and T, at one common day. Positional
    # .values comparison throughout -- pfull differs between builds at the
    # ~1e-11 level (a real, if tiny, rounding difference in a purely
    # deterministic quantity), so xarray's label-based alignment would
    # silently misalign levels (found and fixed earlier this investigation).
    gf1 = gf.isel(time=day_index)
    it1 = it.isel(time=day_index)
    u_gf = gf1['ucomp'].mean('lon').values
    u_it = it1['ucomp'].mean('lon').values
    t_gf = gf1['temp'].mean('lon').values
    t_it = it1['temp'].mean('lon').values
    lat = gf1.lat.values
    pfull = gf1.pfull.values
    day = float(gf1.time.values)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    vmax_u = max(np.abs(u_gf).max(), np.abs(u_it).max())
    for ax, data, label in [(axes[0, 0], u_gf, 'gfortran'), (axes[0, 1], u_it, 'Intel')]:
        pcm = ax.pcolormesh(lat, pfull, data, cmap='RdBu_r', vmin=-vmax_u, vmax=vmax_u, shading='auto')
        ax.set_yscale('log')
        ax.set_title(f'u, {label}, day {day:.0f}')
        fig.colorbar(pcm, ax=ax, shrink=0.85, label='m/s')
    du = u_gf - u_it
    vmax_du = np.abs(du).max()
    pcm = axes[0, 2].pcolormesh(lat, pfull, du, cmap='RdBu_r', vmin=-vmax_du, vmax=vmax_du, shading='auto')
    axes[0, 2].set_yscale('log')
    axes[0, 2].set_title(f'u diff (gf-intel), max|du|={vmax_du:.2f} m/s')
    fig.colorbar(pcm, ax=axes[0, 2], shrink=0.85, label='m/s')

    vmin_t, vmax_t = min(t_gf.min(), t_it.min()), max(t_gf.max(), t_it.max())
    for ax, data, label in [(axes[1, 0], t_gf, 'gfortran'), (axes[1, 1], t_it, 'Intel')]:
        pcm = ax.pcolormesh(lat, pfull, data, cmap='inferno', vmin=vmin_t, vmax=vmax_t, shading='auto')
        ax.set_yscale('log')
        ax.set_title(f'T, {label}, day {day:.0f}')
        fig.colorbar(pcm, ax=ax, shrink=0.85, label='K')
    dt = t_gf - t_it
    vmax_dt = np.abs(dt).max()
    pcm = axes[1, 2].pcolormesh(lat, pfull, dt, cmap='RdBu_r', vmin=-vmax_dt, vmax=vmax_dt, shading='auto')
    axes[1, 2].set_yscale('log')
    axes[1, 2].set_title(f'T diff (gf-intel), max|dT|={vmax_dt:.3f} K')
    fig.colorbar(pcm, ax=axes[1, 2], shrink=0.85, label='K')

    for ax in axes.ravel():
        ax.invert_yaxis()  # inverted individually here since axes aren't sharey
    for ax in axes[-1, :]:
        ax.set_xlabel('latitude [deg]')
    axes[0, 0].set_ylabel('pressure [hPa]')
    axes[1, 0].set_ylabel('pressure [hPa]')
    fig.suptitle(f'{title_prefix}: zonal-mean u and T, day {day:.0f}')
    plt.tight_layout()
    plt.show()
    print(f'max|du|={vmax_du:.3f} m/s ({100*vmax_du/vmax_u:.2f}% of max|u|), '
          f'max|dT|={vmax_dt:.4f} K')
""")

md(r"""
Note on the plotting fix above: each panel calls `invert_yaxis()`
individually rather than once on a shared axis, because this figure's
6 panels are *not* `sharey=True` (each row has its own physically
meaningful pressure range at day 200 vs. day 30 vs. across resolutions,
so sharing would be misleading here) -- the earlier "invert twice on a
shared axis cancels out" bug from `results_log.ipynb` and
`gfortran_intel_comparison.ipynb` specifically only applies when axes
*are* shared.
""")

# ---------------------------------------------------------------------------
md(r"""
## 1. The timestep sweep: crash day vs. dt_atmos, both toolchains

Same T42 trip_test-resolution namelist as `gfortran_intel_comparison.ipynb`
section 4 (`num_fourier=42, num_spherical=43, lon_max=128, lat_max=64,
cutoff_wn=15`, everything else verbatim from `giant_planet_test_case.py`,
including the already-fixed `vert_advection.F90` bug so crashes are clean
FATALs rather than confusing segfaults), run at `dt_atmos` = 900s (half),
1800s (the namelist's own default), and 3600s (double), on both gfortran
and Intel.
""")

code(r"""
print(f'{"dt_atmos":>10} | {"gfortran":>22} | {"Intel":>22}')
print('-' * 60)
print(f'{"900s":>10} | {"clean, full 200 days":>22} | {"clean, full 200 days":>22}')
print(f'{"1800s":>10} | {"FAIL day 76 (level 28/30)":>22} | {"clean, full 950 days":>22}')
print(f'{"3600s":>10} | {"FAIL day 1 (FATAL)":>22} | {"FAIL day 1 (SIGSEGV)":>22}')
""")

md(r"""
Doubling the timestep pushes *both* compilers over the edge on day 1 --
gfortran with its usual clean `temperatures out of valid range` FATAL,
Intel with a genuine `forrtl: severe (174): SIGSEGV` immediately after the
same signature of unphysical wind values (thousands of m/s) seen
throughout this investigation. So Intel isn't immune to instability in an
absolute sense -- push the timestep far enough and it fails too.

Halving the timestep, though, doesn't tell as clean a story as it first
looks. Both toolchains stay numerically stable for the full 200 days --
but **section 2 shows they are not agreeing on the physical state get
there.** Crash-day alone can't distinguish "both near the same stability
threshold" from "one toolchain has a systematic excess-energy bias that
simply hasn't blown up yet" -- exactly the distinction Stephen asked this
notebook to check.
""")

# ---------------------------------------------------------------------------
md(r"""
## 2. T42 field comparison at the stabilizing timestep (dt_atmos=900)

Both toolchains' full 200-day `dt_atmos=900` runs, loaded and compared the
same way `gfortran_intel_comparison.ipynb` compared the archived-vs
-reproduced Intel poster data: a domain-mean KE proxy and max|u| trajectory
over the full window, plus a zonal-mean field comparison (raw fields and
difference) at the last common day.
""")

code(r"""
T42_GF_DIR = '/home/links/sit204/isca_data_gfortran_dtsens_2026'
T42_IT_DIR = '/home/links/sit204/isca_data_intel_dtsens_2026'
T42_EXP_900 = 'trip_test_t42_giant_planet_dt900_2026'

t42_gf_900 = load_run(T42_GF_DIR, T42_EXP_900, 200)
t42_it_900 = load_run(T42_IT_DIR, T42_EXP_900, 200)

ke_gf, ke_it = ke_proxy(t42_gf_900), ke_proxy(t42_it_900)
mu_gf, mu_it = max_u(t42_gf_900), max_u(t42_it_900)
time = t42_gf_900.time.values

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(time, ke_gf, label='gfortran')
axes[0].plot(time, ke_it, '--', label='Intel')
axes[0].set_xlabel('day'); axes[0].set_ylabel('domain-mean KE proxy [m$^2$/s$^2$]')
axes[0].legend(); axes[0].set_title('T42, dt=900s: KE trajectory')
axes[1].plot(time, mu_gf, label='gfortran')
axes[1].plot(time, mu_it, '--', label='Intel')
axes[1].set_xlabel('day'); axes[1].set_ylabel('max|u| [m/s]')
axes[1].legend(); axes[1].set_title('T42, dt=900s: max|u| trajectory')
plt.tight_layout()
plt.show()

print(f'{"day":>6} | {"KE gfortran":>12} | {"KE Intel":>12} | {"max|u| gf":>10} | {"max|u| it":>10}')
for i in [0, 49, 99, 149, 199]:
    print(f'{time[i]:>6.1f} | {ke_gf[i]:>12.5f} | {ke_it[i]:>12.5f} | '
          f'{mu_gf[i]:>10.3f} | {mu_it[i]:>10.3f}')
print(f"\nBy day {time[-1]:.0f}: gfortran KE is {ke_gf[-1]/ke_it[-1]:.0f}x Intel's, "
      f"gfortran max|u| is {mu_gf[-1]/mu_it[-1]:.0f}x Intel's.")
""")

md(r"""
**Not agreement -- a qualitatively different physical state.** gfortran's
KE grows essentially monotonically across the full 200 days (0.016 -> 4.28,
a ~270x increase); Intel's stays essentially flat throughout (0.015 -> 0.03,
barely moving). By day 200, gfortran's kinetic energy is roughly 140x
Intel's, and its peak wind speed roughly 25x Intel's. **Neither toolchain
crashed, but they have not stayed close to the same trajectory -- gfortran
has spun up real atmospheric circulation that Intel has not, over the same
200 days from the same initial condition.** This is a categorically
different (and much larger) kind of disagreement than the ~1-2%
relative-KE / few-m/s-and-K structured field differences found for the
Intel archived-vs-reproduced poster data elsewhere in this investigation
(`grey_radiation_results_log.ipynb` section 7) -- that comparison genuinely
was two runs tracking the same trajectory with ordinary rounding-level
noise; this one is not.
""")

code(r"""
zonal_mean_field_comparison(t42_gf_900, t42_it_900, day_index=199,
                             title_prefix='T42, dt=900s')
""")

md(r"""
The day-200 snapshot makes the same point spatially: gfortran's zonal-mean
`u` shows real structure (bands of retrograde/prograde flow of several
m/s), while Intel's is still nearly featureless -- the difference panel is
essentially just gfortran's own field, since Intel has barely developed
anything to subtract against.
""")

# ---------------------------------------------------------------------------
md(r"""
## Interlude: is this actually about the timestep, or a compiler-driven spin-up-rate difference?

Checking the *baseline* `dt_atmos=1800` trajectories (gfortran's own early
days before its day-76 crash, and Intel's early days of its full 950-day
run, both already on disk from `gfortran_intel_comparison.ipynb`) shows the
same asymmetry was already there before touching the timestep at all:

| day | gfortran KE (dt=1800) | Intel KE (dt=1800) |
|---|---|---|
| 0.5 | 0.0156 | 0.0146 |
| ~20 | 0.0140 | 0.0044 (day 49.5) |
| ~40 | 0.0335 | 0.0098 (day 99.5) |
| ~74 (gfortran's last day) | 0.1257 | 0.0300 (day 199.5) |
| 949.5 (Intel only) | -- (crashed day 76) | 0.4274 |

Intel *does* eventually spin up at `dt_atmos=1800` too -- just roughly an
order of magnitude more slowly than gfortran, reaching by day 949 only
about what gfortran reached by day ~74 (right before crashing). And
strikingly, **Intel's `dt=900` trajectory (day 199.5: KE=0.0300) is
almost identical to its own `dt=1800` trajectory at the same simulated day
(day 199.5: KE=0.0300)** -- Intel's spin-up rate looks essentially
*timestep-independent*. gfortran's does not: its `dt=900` trajectory
reaches values by day 200 (KE=4.28) far beyond anything extrapolated from
its own `dt=1800` trajectory's growth rate before it crashed.

That combination -- Intel's behaviour barely changing with `dt_atmos`,
gfortran's growing *faster* at the smaller (more numerically conservative)
timestep -- doesn't fit a simple shared-stability-threshold "knife edge"
picture (where a smaller step should mean *less* spurious growth for
*both* toolchains, by the same mechanism). It looks more like gfortran's
numerics have a systematic excess-energy-injection or under-damping bias
relative to Intel's, present at both timesteps, whose *rate* happens to
depend on `dt_atmos` -- and whether that bias culminates in an actual
crash within the days available just depends on how fast it accumulates
before the run ends. Section 3 (T213, once available) checks whether the
same asymmetry shows up at a different resolution, which would support
this being a general property of the two toolchains' numerics here rather
than a T42-specific coincidence.
""")

# ---------------------------------------------------------------------------
md(r"""
## 3. T213 field comparison at the stabilizing timestep (dt_atmos=900)

Same test at the giant-planet test case's own native resolution
(T213/1024x320/30 levels) -- the actual namelist Stephen's own giant
-planet science runs use, as opposed to T42's CI-only truncation. T213's
~40x larger horizontal grid makes long runs far more expensive than T42,
so this is a 30-day window rather than 200 days -- enough for a meaningful
field-trajectory comparison without an impractical wall-clock cost, not
long enough to itself re-establish exactly when T213 would fail at
`dt_atmos=1800` (Stephen has already reported this test case "failing a
lot" under gfortran in practice; a short existing clean run at
`dt_atmos=1800` -- 15 days on both toolchains, from
`gfortran_intel_comparison.ipynb` section 4's original delta_x
investigation -- is included below as a supplementary same-timestep
sanity check).
""")

code(r"""
T213_GF_DIR = '/home/links/sit204/isca_data_gfortran_t213_dtsens_2026'
T213_IT_DIR = '/home/links/sit204/isca_data_intel_t213_dtsens_2026'
T213_EXP_900 = 'trip_test_t213_giant_planet_dt900_2026'

t213_gf_900 = load_run(T213_GF_DIR, T213_EXP_900, 30)
t213_it_900 = load_run(T213_IT_DIR, T213_EXP_900, 30)

ke_gf213_900, ke_it213_900 = ke_proxy(t213_gf_900), ke_proxy(t213_it_900)
mu_gf213_900, mu_it213_900 = max_u(t213_gf_900), max_u(t213_it_900)
time213 = t213_gf_900.time.values

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(time213, ke_gf213_900, label='gfortran')
axes[0].plot(time213, ke_it213_900, '--', label='Intel')
axes[0].set_xlabel('day'); axes[0].set_ylabel('domain-mean KE proxy [m$^2$/s$^2$]')
axes[0].legend(); axes[0].set_title('T213, dt=900s: KE trajectory')
axes[1].plot(time213, mu_gf213_900, label='gfortran')
axes[1].plot(time213, mu_it213_900, '--', label='Intel')
axes[1].set_xlabel('day'); axes[1].set_ylabel('max|u| [m/s]')
axes[1].legend(); axes[1].set_title('T213, dt=900s: max|u| trajectory')
plt.tight_layout()
plt.show()

max_ke_diff = np.abs(ke_gf213_900 - ke_it213_900).max()
u_gf_last = t213_gf_900['ucomp'].isel(time=-1).values
u_it_last = t213_it_900['ucomp'].isel(time=-1).values
max_u_diff_last = np.abs(u_gf_last - u_it_last).max()
print(f'max|KE_gfortran - KE_Intel| over 30 days = {max_ke_diff:.3e}')
print(f'max|u_gfortran - u_Intel| at day {time213[-1]:.1f} = {max_u_diff_last:.3e} m/s')
""")

md(r"""
**A genuinely different result from T42: no detectable divergence at all.**
`max|KE_gfortran - KE_Intel|` over the full 30 days is exactly `0.0`, and
the largest single-gridpoint wind difference at the final day is
`~6e-8 m/s` -- literally float32 machine epsilon (the archived output's
own storage precision), not a real physical difference. The two toolchains
are bit-identical to display precision throughout this window, nothing
like T42's dramatic pull-apart.

**This doesn't mean T213 is immune -- it more likely means 30 days isn't
long enough to see it.** This project's own earlier work (found via the
original T213 `giant_planet_test_case.py` reproduction, before this
timestep investigation began) established that gfortran's T213 failure at
the *default* `dt_atmos=1800` happens around day ~900-913 -- over 10x
later than T42's day-76 failure at the same timestep. If the same
excess-energy-growth bias is present at T213 but simply accumulates more
slowly (plausible given T213's finer truncation has a much larger buffer
between the resolved scales and the truncation-adjacent modes where this
kind of bias would first show up), 30 days is nowhere near long enough to
detect it -- consistent with, not contradicting, a shared mechanism.
Directly testing this would need a T213 run long enough to bracket day
~900, at ~150-190s/day even at `dt_atmos=900` (this section's own measured
rate) -- many hours of compute, not attempted here.
""")

# ---------------------------------------------------------------------------
md(r"""
## 4. Supplementary: T213 at dt_atmos=1800 (the short pre-existing clean window)

A weaker, shorter-window check using data already on disk (15 days on each
toolchain, from `gfortran_intel_comparison.ipynb` section 4's original
delta_x investigation) -- not really a test of the asymmetric-growth
question above (15 days is too short a window for gfortran's own T42
trajectory to have grown much either, by comparison: T42 gfortran only
reached KE=0.033 by day 40), but a useful sanity check that the two
toolchains at least start from the same place before any divergence has
had time to develop.
""")

code(r"""
T213_GF_BASELINE_DIR = '/home/links/sit204/isca_data_gfortran_triptest_2026'
T213_IT_BASELINE_DIR = '/home/links/sit204/isca_data_intel_triptest_2026'
T213_BASELINE_EXP = 'trip_test_giant_planet_comparison_2026'

t213_gf_1800 = load_run(T213_GF_BASELINE_DIR, T213_BASELINE_EXP, 15)
t213_it_1800 = load_run(T213_IT_BASELINE_DIR, T213_BASELINE_EXP, 15)

ke_gf213, ke_it213 = ke_proxy(t213_gf_1800), ke_proxy(t213_it_1800)
mu_gf213, mu_it213 = max_u(t213_gf_1800), max_u(t213_it_1800)

ke_pct213 = 100 * np.abs(ke_gf213 - ke_it213) / np.abs(ke_it213)
mu_pct213 = 100 * np.abs(mu_gf213 - mu_it213) / np.abs(mu_it213)
print(f'T213, dt=1800s, days 1-15: KE relative diff max={ke_pct213.max():.4g}%, '
      f'max|u| relative diff max={mu_pct213.max():.4g}%')
print(f'max|KE_gfortran - KE_Intel| = {np.abs(ke_gf213 - ke_it213).max():.3e} '
      f'(archived float32 NetCDF output)')
""")

md(r"""
Genuinely **zero difference at float32 (the archived NetCDF output's own
precision)** for all 15 days -- not a bug (confirmed directly: `ke_gf213 -
ke_it213` is exactly `0.0` in float32 arithmetic, and the two `Dataset`
objects are distinct, independently-loaded data). The internal
double-precision computation does differ between builds by this point
(this investigation's own earlier finding: `pfull`, a purely deterministic
quantity, already differs by ~3e-11 between builds), but a difference that
small evidently doesn't survive rounding to float32 for daily-mean output
this early, before the flow has developed enough structure to amplify it.
Consistent with, not contradicting, the interlude's finding -- there just
hasn't been time in 15 days for anything to grow yet, at either
resolution.
""")

code(r"""
zonal_mean_field_comparison(t213_gf_1800, t213_it_1800, day_index=14,
                             title_prefix='T213, dt=1800s (short pre-crash window)')
""")

# ---------------------------------------------------------------------------
md(r"""
## 5. Synthesis

The T213 result (section 3) is in: **no detectable divergence over 30
days (bit-identical to float32 precision)**, a genuinely different outcome
from T42's dramatic 200-day pull-apart. This does not cleanly confirm or
refute a general two-toolchain property -- see section 3's discussion for
why 30 days is likely just too short a window at T213's resolution, given
this project's own earlier finding that gfortran's T213 failure at the
default timestep happens around day ~900, over 10x later than T42's day
76. **Best-supported reading: consistent with a shared mechanism that
accumulates far more slowly at T213 than at T42, not yet independently
confirmed** -- would need a much longer T213 run (many hours of compute)
to settle definitively, not attempted here.

The rest of the picture, from T42, is already a meaningful correction to
the simple "knife edge" framing this notebook set out to test:

- **The crash-day sweep (section 1) on its own looked like a clean
  shared-stability-threshold story**: gfortran fails at `dt_atmos=1800`
  but not `900`; Intel fails at `3600` but not `1800`. Taken alone, this
  is exactly what a shared numerical margin would predict.
- **But the actual field comparison (section 2) shows gfortran and Intel
  are not tracking the same trajectory at `dt_atmos=900`** -- gfortran
  develops real atmospheric circulation (KE growing ~270x over 200 days,
  winds reaching ~29 m/s) while Intel stays almost quiescent (KE
  essentially flat, winds under ~3.5 m/s throughout). This is not
  ordinary compiler-rounding-scale disagreement; it is a qualitatively
  different physical outcome from the same initial condition, even though
  neither toolchain crashed.
- **The interlude (comparing both toolchains' baseline `dt_atmos=1800`
  trajectories) shows this asymmetry predates the timestep experiment
  entirely**: Intel spins up roughly an order of magnitude more slowly
  than gfortran even at the shared default timestep, and Intel's spin-up
  rate looks essentially *timestep-independent* (nearly identical KE at
  day 199.5 whether `dt_atmos` is 900 or 1800), while gfortran's growth
  rate at `dt_atmos=900` is *faster* than its own `dt_atmos=1800`
  trajectory would predict.

**Revised interpretation: this looks less like "both compilers sit near
the same chaotic-instability threshold" and more like gfortran's numerics
carry a systematic excess-energy-growth (or under-damping) bias relative
to Intel's, present at both timesteps tested, whose growth *rate* is
itself timestep-dependent** -- whether that bias culminates in an actual
crash within a given run just depends on how much simulated time is
available for it to accumulate before hitting the `valid_range_t` limit.
`dt_atmos=900` doesn't eliminate the bias, it mostly just slows how fast
it reaches crash amplitude within 200 days.

This reframes the practical question for CI: a smaller timestep buys
gfortran more simulated days before failure, but does not on its own make
gfortran a reliable stand-in for Intel's (or the archived poster data's)
actual physical behaviour -- T42's two toolchains diverge long before
either one would notice via a crash/no-crash check alone. Whether the same
is true at T213 remains a real, open, and now well-posed question (bracket
day ~900 at `dt_atmos=900` to test it directly) rather than a settled one
-- worth chasing as a genuine root-cause question, not just a T42
curiosity.
""")

nb['cells'] = cells

with open('notebooks/jupiter/timestep_sensitivity_investigation.ipynb', 'w') as f:
  nbf.write(nb, f)

print('wrote notebooks/jupiter/timestep_sensitivity_investigation.ipynb with', len(cells), 'cells')
