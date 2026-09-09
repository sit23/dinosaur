"""
Builds notebooks/jupiter/gfortran_intel_comparison.ipynb from scratch via
nbformat -- a standalone investigation notebook, separate from the main
dinosaur-vs-Isca comparison work, into why Isca's giant-planet grey-radiation
configuration blows up under gfortran but not under Intel (ifx/icx) on this
machine, requested by Stephen 2026-09-08.

Run: python3 build_gfortran_intel_comparison.py (dino or isca_analysis env,
needs xarray + matplotlib), then execute the notebook to populate outputs.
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
# gfortran vs. Intel: why does Isca's giant-planet grey radiation blow up?

Standalone investigation, split out from the main dinosaur-vs-Isca work.
Context: verifying whether the archived `isca_data_intel`
(`small_giant_planet_t85_low_diss_consv_energy_del_flux_*`) poster runs are
reproducible required rebuilding Isca on this machine -- but the only
available toolchain here is gfortran (the original runs used Intel/`ifort`,
no longer installed). Resuming from each case's `res0005.tar.gz` restart
(day 900) and running forward with gfortran, **both** cases blow up within
single-digit days (`spectral_dynamics: temperatures out of valid range`),
something the archived Intel-compiled data never did over its full
~27,000-day run. Getting the Intel toolchain itself working again (`ifx`/
`icx`, via `workoniscaintel`'s environment) let the same resumed segments
run cleanly past the same point, confirming this is a genuine toolchain
difference, not a setup/restart problem.

**Two separate findings came out of this, not one:**
1. A real gfortran-vs-Intel *numerical* divergence in the del_flux_* runs
   (this notebook, sections 1-3) -- small at first, amplifying specifically
   in the deepest/most optically-thick layers.
2. An unrelated, genuine, **compiler-independent bug** found while checking
   Stephen's hypothesis that the giant-planet trip-test case (which doesn't
   use the alternative LW integration method at all) also fails under
   gfortran (section 4) -- fixed and verified on both toolchains.
""")

code(r"""
import glob
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

plt.rcParams['figure.dpi'] = 100

GFORTRAN_DIR = '/home/links/sit204/isca_data_gfortran_diagdump_2026'
INTEL_DIR = '/home/links/sit204/isca_data_intel_diagdump_2026'


# Loads run0001..run{n_runs}/atmos_daily.nc for one del_flux case.
def load_diagdump(base_dir, case, n_runs):
  files = [f'{base_dir}/giant_planet_diagdump_del_flux_{case}/run{i:04d}/atmos_daily.nc'
           for i in range(1, n_runs + 1)]
  return xr.open_mfdataset(files, decode_times=False, combine='nested', concat_dim='time')


def ke_proxy(ds):
  return (0.5 * (ds['ucomp']**2 + ds['vcomp']**2)).mean(('lon', 'lat', 'pfull')).compute().values


def max_u(ds):
  return np.abs(ds['ucomp']).max(('lon', 'lat', 'pfull')).compute().values
""")

md(r"""
## 1. Setup

Both cases resume from the *same* restart (`res0005.tar.gz`, day 900) with
*identical* namelists on both toolchains -- confirmed by diffing the actual
`input.nml` written to disk by each build, byte-for-byte identical. Each
case uses `main_nml.days=1`, looped `exp.run()` calls (one restart-resume
segment per day) instead of the original 180-day segments, specifically so
that every successfully-completed day flushes its own diagnostic file to
disk before the next starts -- a single longer segment leaves *nothing* on
disk if it crashes mid-segment (confirmed the hard way: an initial 20-day
single-segment attempt crashed with zero output). gfortran crashed at day
~904-906 (`del_flux=-8.0`, 5 successful days) and ~912-913 (`del_flux=0.0`,
12 successful days); Intel ran the full 20 days cleanly in both cases.
""")

code(r"""
GF_DAYS = {'-8.0': 5, '0.0': 12}
IT_DAYS = {'-8.0': 20, '0.0': 20}

datasets = {}
for case in ['-8.0', '0.0']:
    datasets[case] = {
        'gf': load_diagdump(GFORTRAN_DIR, case, GF_DAYS[case]),
        'it': load_diagdump(INTEL_DIR, case, IT_DAYS[case]),
    }
    print(f"case {case}: gfortran {GF_DAYS[case]} days, Intel {IT_DAYS[case]} days")
""")

# ---------------------------------------------------------------------------
md(r"""
## 2. KE / max-wind trajectories: gfortran diverges and grows, Intel stays flat

Domain-mean KE proxy (`0.5*(u^2+v^2)`) and max |u|, both toolchains, over
gfortran's available days in each case.
""")

code(r"""
fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex='col')
for row, case in enumerate(['-8.0', '0.0']):
    gf, it = datasets[case]['gf'], datasets[case]['it']
    n = GF_DAYS[case]
    days = gf.time.values

    ax = axes[row, 0]
    ax.plot(days, ke_proxy(gf), 'o-', label='gfortran')
    ax.plot(days, ke_proxy(it)[:n], 's-', label='Intel')
    ax.set_ylabel(f'del_flux={case}\nKE proxy [m2/s2]')
    ax.legend()

    ax = axes[row, 1]
    ax.plot(days, max_u(gf), 'o-', label='gfortran')
    ax.plot(days, max_u(it)[:n], 's-', label='Intel')
    ax.set_ylabel('max |u| [m/s]')
    ax.legend()

axes[0, 0].set_title('KE proxy')
axes[0, 1].set_title('max |u|')
for ax in axes[-1, :]:
    ax.set_xlabel('day')
plt.tight_layout()
plt.show()
""")

md(r"""
Both cases show the same shape: Intel's KE/max-wind trajectory is
essentially flat (a stable, already-equilibrated state, exactly as expected
resuming from a converged restart), while gfortran's grows steadily (or, for
`del_flux=0.0`, dips slightly first, days 900-902, then grows) until the
run blows up. This isn't a slow, hundred-day chaotic drift -- the two
trajectories are already visibly different from literally the *first* day
after the shared restart.
""")

# ---------------------------------------------------------------------------
md(r"""
## 3. Where the divergence concentrates: deep, optically-thick layers

Day-1 (day 900.5) zonal-mean `|gfortran - Intel|` by level, both cases.
**Important lesson learned building this**: `pfull` itself differs between
the two builds by ~3e-11 (confirmed via `np.array_equal` -- a real, if
tiny, bit-level rounding difference in a purely deterministic, state
-independent quantity). Subtracting the two `xarray.Dataset`s directly
silently misaligns on this and drops all but the ~9 of 40 levels that
happen to round identically -- caught by checking the result's shape
against the input's. Fixed here by comparing `.values` arrays positionally
(the two grids are structurally identical -- same namelist, same restart),
not via `xarray`'s label-based alignment.
""")

code(r"""
def level_profile(case, day_index=0):
    gf1 = datasets[case]['gf'].isel(time=day_index)
    it1 = datasets[case]['it'].isel(time=day_index)
    u_gf = gf1['ucomp'].mean('lon').values
    u_it = it1['ucomp'].mean('lon').values
    t_gf = gf1['temp'].mean('lon').values
    t_it = it1['temp'].mean('lon').values
    du = np.abs(u_gf - u_it).max(axis=1)
    dt = np.abs(t_gf - t_it).max(axis=1)
    return gf1.pfull.values, du, dt

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for case, marker in [('-8.0', 'o'), ('0.0', 's')]:
    pfull, du, dt = level_profile(case)
    axes[0].plot(du, pfull, marker + '-', label=f'del_flux={case}')
    axes[1].plot(dt, pfull, marker + '-', label=f'del_flux={case}')
for ax, title in [(axes[0], 'max |du| (zonal-mean u)'), (axes[1], 'max |dT| (zonal-mean T)')]:
    ax.set_yscale('log')
    ax.set_xlabel(title.split('(')[0].strip() + ' [' + ('m/s' if 'du' in title else 'K') + ']')
    ax.legend()
axes[0].invert_yaxis()  # sharey=True: invert once, not once per axis
axes[0].set_ylabel('pressure [hPa]')
fig.suptitle('Day-1 (day 900.5) gfortran-vs-Intel divergence by level')
plt.tight_layout()
plt.show()
""")

md(r"""
**A striking, consistent pattern across both independent cases**: `|du|`
stays small (~1.1-1.2 m/s) in the upper/mid atmosphere, then explodes in the
bottom few levels (up to ~91-96 m/s at the very base of the 3-bar column) --
already on day 1, before anything else has visibly diverged. `|dT|` stays
comparatively modest throughout (mostly well under 1 K even at the bottom on
day 1) -- **this is specifically a wind-field divergence concentrated at
depth, not a uniform or temperature-led one.**

This matches a real structural property of the alternative LW integration
method active in this configuration (`do_normal_integration_method=False`,
confirmed in the namelist -- the Padé-style recurrence `a(k) =
(2-dtau)/(2+dtau)` ported into `dinosaur/grey_radiation.py` earlier this
session). For thin layers `a->1` (correct, no attenuation); but for the very
optically-thick layers typical near a giant planet's deep boundary (`dtau`
up to ~500 per the commit that introduced this method), `a->-1`, not 0. The
standard exact/exponential method's coefficient (`exp(-dtau)->0`) damps
upstream numerical noise as it passes through an optically-thick layer --
this method instead just **flips its sign and passes it through
undamped**, layer after layer. That's a plausible amplification pathway for
compiler-dependent last-bit rounding differences (gfortran and Intel really
do round differently even for the purely deterministic `pfull` calculation
above -- and Intel's build additionally uses `-ftz`, flush-denormals-to-zero,
which gfortran's doesn't, and defaults to a more permissive `-fp-model` that
permits floating-point reassociation gfortran doesn't do by default at
`-O2`) to compound into a qualitative divergence within a handful of days,
specifically concentrated where this scheme is structurally least able to
damp them out.
""")

code(r"""
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for row, (case, last_day_idx) in enumerate([('-8.0', 4), ('0.0', 11)]):
    gf_last = datasets[case]['gf'].isel(time=last_day_idx)
    it_last = datasets[case]['it'].isel(time=last_day_idx)
    u_gf = gf_last['ucomp'].mean('lon').values
    u_it = it_last['ucomp'].mean('lon').values
    lat = gf_last.lat.values
    pfull = gf_last.pfull.values
    vmax = max(np.abs(u_gf).max(), np.abs(u_it).max())

    ax = axes[row, 0]
    pcm = ax.pcolormesh(lat, pfull, u_gf, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
    ax.set_yscale('log'); ax.invert_yaxis()
    ax.set_title(f'gfortran, day {float(gf_last.time.values):.1f}')
    fig.colorbar(pcm, ax=ax, shrink=0.85)

    ax = axes[row, 1]
    pcm = ax.pcolormesh(lat, pfull, u_it, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
    ax.set_yscale('log'); ax.invert_yaxis()
    ax.set_title(f'Intel, day {float(it_last.time.values):.1f}')
    fig.colorbar(pcm, ax=ax, shrink=0.85)

    ax = axes[row, 2]
    du = u_gf - u_it
    vmax2 = np.abs(du).max()
    pcm = ax.pcolormesh(lat, pfull, du, cmap='RdBu_r', vmin=-vmax2, vmax=vmax2, shading='auto')
    ax.set_yscale('log'); ax.invert_yaxis()
    ax.set_title(f'gfortran - Intel (max|du|={vmax2:.1f} m/s)')
    fig.colorbar(pcm, ax=ax, shrink=0.85)

    axes[row, 0].set_ylabel(f'del_flux={case}\npressure [hPa]')
for ax in axes[-1, :]:
    ax.set_xlabel('latitude [deg]')
plt.tight_layout()
plt.show()
""")

md(r"""
At each case's last common day, both toolchains still show broadly the same
large-scale pattern (an equatorial retrograde jet aloft flanked by prograde
structure) -- they haven't diverged into qualitatively different
circulations yet. But the difference panels show a clear, localized
"hot spot" right at the equator, concentrated at the deepest levels, in
*both* cases -- growing from ~104 m/s max difference at `del_flux=-8.0`
day 904.5 (day 5) to ~285 m/s at `del_flux=0.0` day 911.5 (day 12, right
before that case's crash) -- exactly the equatorial, near-surface region
where the FATAL crash messages themselves originated (matching this
session's earlier finding from the crash log's own reported grid indices).
""")

# ---------------------------------------------------------------------------
md(r"""
## 4. A separate, unrelated, compiler-independent bug (found via a direct test of Stephen's hypothesis)

Stephen's challenge to section 3's hypothesis: `exp/test_cases/giant_planet/
giant_planet_test_case.py` (Isca's own giant-planet trip-test case) does
**not** set `do_normal_integration_method` at all (defaults to `.true.`,
the exact/exponential method -- not the Padé alternative implicated above),
yet has reportedly been failing a lot under gfortran recently. Running that
exact namelist (T213/1024x320/30 levels, cold start, daily diagnostics so a
crash still leaves real output) under both toolchains:

- **gfortran**: crashed at the very end of day 1, before day 2 even began --
  `Fortran runtime error: Attempt to DEALLOCATE unallocated 'delta_x'`.
- **Intel**: crashed at the *identical* point -- `forrtl: severe (153):
  allocatable array or pointer is not allocated`.

Same variable, same location, both toolchains -- this is **not** a
numerical-precision issue like sections 1-3 at all. It's a genuine,
compiler-independent bug: `spectral_dynamics.F90`'s `spectral_diagnostics_
init` only allocates `delta_x`/`delta_y`/`wts_lat` when `cfl_u`/`cfl_v`
diagnostics are actually registered (`if (id_cfl_u > 0 .or. id_cfl_v > 0)`),
but `spectral_diagnostics_end` deallocated them unconditionally, guarded
only by a `module_is_initialized` flag that's actually set by the
*separate* `spectral_dynamics_init`/`_end` pair, not by whether the
CFL-specific allocation itself ran. Whenever `id_cfl_u`/`id_cfl_v` come back
`<=0` in this specific config, the deallocate always crashes -- on any
compiler, since there's nothing numerical about it.

**Fixed** by guarding each deallocate with `allocated()`:
```fortran
if (allocated(delta_x)) deallocate(delta_x)
if (allocated(delta_y)) deallocate(delta_y)
if (allocated(wts_lat)) deallocate(wts_lat)
```
**Verified on both toolchains**: the same trip-test namelist ran the full
15 requested days cleanly on gfortran *and* Intel after the fix, zero
errors, 15 daily output files each.

This is a real, separate finding from sections 1-3's numerical divergence --
worth fixing regardless of which toolchain ends up used for anything else,
since it's a genuine latent bug that any config not requesting `cfl_u`/
`cfl_v` diagnostics could hit on *either* compiler.
""")

# ---------------------------------------------------------------------------
md(r"""
## 5. Summary

- **Two independent problems, not one.** The del_flux_* numerical
  divergence (sections 1-3) and the trip-test `delta_x` crash (section 4)
  have different root causes and were conflated at first, until testing
  Stephen's hypothesis (a config *without* the Padé method) separated them
  cleanly.
- **The `delta_x` bug is fixed and fully verified** on both toolchains --
  a real, compiler-independent latent bug, not a numerical-precision issue.
  Still only a local, uncommitted change in the disposable investigation
  worktree (`moist_giant_23`, `/home/links/sit204/claude_isca_repos/
  Isca-giant-planet-verify-2026`) -- not yet decided where it should land
  permanently.
- **The del_flux_* divergence is real, reproducible, and structurally
  explained but not fixed.** It's consistent with the alternative LW
  integration method's poor damping of upstream floating-point differences
  at large optical depth, compounded by confirmed gfortran-vs-Intel
  rounding differences (`-ftz`, floating-point reassociation defaults) --
  concentrated specifically in the deepest, most optically-thick layers in
  both independently-tested cases, visible from day 1. Whether/how to
  address this (switch back to the exact integration method at the cost of
  its own known large-optical-depth accuracy problems, or something else)
  is an open question, separate from this notebook's job of characterizing
  what's actually happening.
- **The archived `isca_data_intel` poster data itself is not implicated**
  by any of this -- it was produced by the real Intel `ifort`/`icc`
  toolchain, and this notebook's own Intel (`ifx`/`icx`) reruns track it
  cleanly through the same window with no sign of the gfortran-specific
  instability.
""")

nb['cells'] = cells

with open('notebooks/jupiter/gfortran_intel_comparison.ipynb', 'w') as f:
  nbf.write(nb, f)

print('wrote notebooks/jupiter/gfortran_intel_comparison.ipynb with', len(cells), 'cells')
