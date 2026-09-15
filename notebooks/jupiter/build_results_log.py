"""
Builds notebooks/jupiter/results_log.ipynb from scratch via nbformat.

This is a *builder* script, not the notebook itself -- run it to regenerate
results_log.ipynb, then execute the notebook (jupyter nbconvert --execute)
to populate outputs/plots/videos. Kept as a standalone script (rather than
hand-editing the .ipynb JSON) so the notebook's structure is version-control
friendly and easy to extend with new runs/sections later.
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
# Jupiter GCM results log — `dinosaur` on GPU

Working log for the GPU-native Jupiter GCM built on Google's `dinosaur` JAX
dynamical core (fork branch `jupiter-gpu`), plus an independent comparison
build in SpeedyWeather.jl. Supersedes the earlier standalone results page —
this notebook is the primary place results/analysis/movies get tracked from
here on, and can just be re-run (`jupyter nbconvert --execute`) as new runs
are added.

**Contents**
1. Reference case: Lian & Showman (2008/2010) forcing, T85, 1000 days
2. Polar-instability diagnosis (eddy KE, zonal-wavenumber spectra)
3. Filter / timestep comparison series
4. T213 and short stability-test runs
5. Held-Suarez isolation experiment (forcing amplitude vs. dynamics)
6. `dinosaur` vs. Isca numerics — why does Isca not show this?
7. SpeedyWeather.jl independent comparison
8. Open questions / next steps
""")

code(r"""
import glob
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from IPython.display import HTML

plt.rcParams['figure.dpi'] = 100

RUNS_DIR = 'runs'
MOVIES_DIR = 'movies'

def load_run(name):
    files = sorted(glob.glob(f'{RUNS_DIR}/{name}/*_chunk_*.nc'))
    ds = xr.open_mfdataset(files, combine='by_coords').sortby('time')
    return ds

def show_movie(name, width=700):
    path = f'{MOVIES_DIR}/{name}_u.mp4'
    return HTML(f'<video width="{width}" controls><source src="{path}" type="video/mp4"></video>')

def first_nonfinite_day(ds, var='total_kinetic_energy'):
    vals = ds[var].values
    bad = np.where(~np.isfinite(vals))[0]
    if bad.size == 0:
        return None
    return int(ds.time.values[bad[0]])

def peak_finite_ke(ds, var='total_kinetic_energy'):
    vals = ds[var].values
    t = ds.time.values
    finite = np.isfinite(vals)
    if not finite.any():
        return None, None
    idx = int(np.nanargmax(np.where(finite, vals, np.nan)))
    return float(vals[idx]), int(t[idx])

def eddy_kinetic_energy(ds, time_index):
    u = ds['u'].isel(time=time_index)
    v = ds['v'].isel(time=time_index)
    u_eddy = u - u.mean('lon')
    v_eddy = v - v.mean('lon')
    eke = 0.5 * (u_eddy**2 + v_eddy**2)
    return eke.mean('lon')  # -> (level, lat)
""")

# ---------------------------------------------------------------------------
md(r"""
## 1. Reference case: Lian-Showman, T85, 1000 days

`run_lian_showman_t85_1000day.py` — the primary long integration this
investigation is built around. Standard Lian & Showman equilibrium-temperature
relaxation (dTy=8K, deep isothermal + constant-potential-temperature taper
per their Fig. 1), Jupiter radius/rotation/gravity, exponential spectral
filter (order=1.5, cutoff=0.8, tau=0.00875 nondim).
""")

code(r"""
ref = load_run('lian_showman_t85_1000day')
ref_nan_day = first_nonfinite_day(ref)
ref_peak_ke, ref_peak_day = peak_finite_ke(ref)
ref_baseline_ke = float(ref['total_kinetic_energy'].isel(time=slice(0, 5)).mean())
print('reference case: first non-finite total_kinetic_energy at day', ref_nan_day)
print(f'peak (finite) KE = {ref_peak_ke:.1f} at day {ref_peak_day}'
      f' ({ref_peak_ke / ref_baseline_ke:.0f}x the day 0-50 baseline of {ref_baseline_ke:.1f})')
""")

code(r"""
fig, ax = plt.subplots(figsize=(8, 4))
ax.semilogy(ref.time, ref['total_kinetic_energy'], color='tab:blue', label='total KE')
if ref_nan_day is not None:
    ax.axvline(ref_nan_day, color='tab:red', ls='--', label=f'first NaN, day {ref_nan_day}')
ax.set_xlabel('day')
ax.set_ylabel('total kinetic energy (nondim, log scale)')
ax.set_title('Lian-Showman T85, 1000 day: domain KE')
ax.legend()
plt.show()
""")

md(r"""
This run never actually crashes (goes non-finite) within its 1000-day
window — but KE is still climbing at day 1000, having reached roughly
100x its day 0-50 baseline (printed above). "Stable" isn't the right word
for this case; it's better described as *still blowing up, just not yet
to the point of numerical failure*. Distinguishing "reached a large but
finite KE, still rising" from "actually went to NaN/Inf" matters for
reading the comparison table in section 3 below.

### Deep-atmosphere temperature evolution

Is the deep atmosphere close to radiative-relaxation equilibrium by the time
the run reaches its later stages, or still evolving? Lian & Showman (2008)
Fig. 1 has `Tref` peaking near 600K at their model base (25 bar); this port's
taper calibration (const_theta=155.5K, p_crossover=0.95 bar) gives ~400K at
25 bar instead — confirmed intentional, not a bug, matches the source paper's
qualitative shape.
""")

code(r"""
deep_level = -1  # deepest sigma level (closest to surface)
sigma_val = float(ref.level.values[deep_level])
deep_T = ref['temperature'].isel(level=deep_level)
deep_T_mean = deep_T.mean(['lon', 'lat'])
deep_T_max = deep_T.max(['lon', 'lat'])

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(ref.time, deep_T_mean, label='domain mean')
ax.plot(ref.time, deep_T_max, label='domain max', alpha=0.7)
if ref_nan_day is not None:
    ax.axvline(ref_nan_day, color='tab:red', ls='--', alpha=0.5)
ax.set_xlabel('day')
ax.set_ylabel('temperature [K]')
ax.set_title(f'Deepest level (sigma={sigma_val:.3f}) temperature vs. time')
ax.legend()
plt.show()
""")

md("### Movie: zonal wind, mid-level (sigma≈0.5)")
code("show_movie('lian_showman_t85_1000day')")

# ---------------------------------------------------------------------------
md(r"""
## 2. Polar-instability diagnosis

The KE blow-up above is not a genuine jet instability -- it's the classic
spectral-model "pole problem". Diagnosed via eddy (non-zonal-mean) kinetic
energy as a function of level/latitude, and the zonal-wavenumber spectrum of
`u` at the pole vs. the equator, both computed directly from the raw output
below (not just asserted from memory).
""")

code(r"""
# eddy KE just before the blow-up, as a function of level and latitude
pre_blowup_day = (ref_nan_day - 20) if ref_nan_day is not None else int(ref.time.values[-2])
t_idx = int(np.argmin(np.abs(ref.time.values - pre_blowup_day)))
eke = eddy_kinetic_energy(ref, t_idx).compute()

fig, ax = plt.subplots(figsize=(9, 4))
pcm = ax.pcolormesh(ref.lat, ref.level, np.log10(eke.values + 1e-12), shading='auto', cmap='inferno')
fig.colorbar(pcm, ax=ax, label='log10(eddy KE)')
ax.set_xlabel('latitude [deg]')
ax.set_ylabel('sigma level')
ax.invert_yaxis()
ax.set_title(f'Eddy KE, day {int(ref.time.values[t_idx])} (shortly before blow-up)')
plt.show()
""")

code(r"""
# zonal-wavenumber spectrum of u at the same time/level: pole vs equator
level_idx = int(np.argmin(np.abs(ref.level.values - 0.5)))
u_snap = ref['u'].isel(time=t_idx, level=level_idx).compute()

lat_vals = ref.lat.values
pole_j = int(np.argmax(np.abs(lat_vals)))       # highest-latitude row
equator_j = int(np.argmin(np.abs(lat_vals)))    # closest to equator

pole_spectrum = np.abs(np.fft.rfft(u_snap.isel(lat=pole_j).values))
equator_spectrum = np.abs(np.fft.rfft(u_snap.isel(lat=equator_j).values))

fig, ax = plt.subplots(figsize=(8, 4))
wavenumbers = np.arange(len(pole_spectrum))
ax.semilogy(wavenumbers, pole_spectrum, label=f'pole (lat={lat_vals[pole_j]:.1f})', marker='o', ms=3)
ax.semilogy(wavenumbers, equator_spectrum, label=f'equator (lat={lat_vals[equator_j]:.1f})', marker='o', ms=3)
ax.set_xlim(0, 20)
ax.set_xlabel('zonal wavenumber m')
ax.set_ylabel('|FFT(u)|')
ax.set_title('Zonal wavenumber spectrum: pole vs. equator')
ax.legend()
plt.show()
""")

md(r"""
**Reading**: eddy KE concentrates almost entirely at the highest-latitude
rows, and is dominated there by the lowest wavenumbers (m=1, m=2) rather than
a broad spectrum — the equatorial spectrum by contrast spans many
wavenumbers. That's the signature of a numerical pole artifact, not a real
baroclinic/barotropic instability, which would show a broad spectrum
growing at the latitude of the jet, not preferentially at the pole.

Code investigation (not reproduced here, see the branch's commit history and
[[project_dinosaur_jupiter_gpu]] memory) found the likely mechanism:
`dinosaur`'s explicit nonlinear tendencies use `sec2_lat` (1/cos²θ) pervasively
in the vorticity-divergence formulation (`primitive_equations.py`), the
standard Bourke/Hoskins-Simmons technique, and `held_suarez.py`'s own
Rayleigh-drag term divides by `cos_lat**2` again on top. Isca's dycore also
uses this formulation but recovers u, v via `u·cos(lat)` and divides by
`cos(lat)` (not squared) only once — and, more importantly, Isca's
leapfrog + semi-implicit + Robert-Asselin-filter time-stepping has continuous
extra dissipation as a structural side effect that `dinosaur`'s single-step
4-stage IMEX-RK scheme (`imex_rk_sil3`) has no equivalent of. Isca has no
dedicated polar filter either — its robustness likely comes from that
structural damping, not an explicit pole fix.
""")

# ---------------------------------------------------------------------------
md(r"""
## 3. Filter / timestep comparison series

Every filter/timestep variant tried made the T85 Lian-Showman blow-up happen
**faster**, not slower — a counter-intuitive, now well-replicated pattern.
""")

code(r"""
variants = {
    'reference (dt=5min, exp. filter tau=0.00875)': 'lian_showman_t85_1000day',
    'halved dt=2.5min': 'lian_showman_t85_halfdt_1000day',
    '10x shorter tau=0.000875': 'lian_showman_t85_shorttau_1000day',
    'filter order 1.5->18': 'lian_showman_t85_highorder_1000day',
    'del^4 hyperdiffusion (order=2, tau=10day)': 'lian_showman_t85_hdiff_1000day',
}

fig, ax = plt.subplots(figsize=(9, 5))
summary_rows = []
for label, run_name in variants.items():
    ds = load_run(run_name)
    nan_day = first_nonfinite_day(ds)
    peak_ke, peak_day = peak_finite_ke(ds)
    tag = f'crashed day {nan_day}' if nan_day is not None else f'still rising, peak {peak_ke:.0f} @ day {peak_day}'
    ax.semilogy(ds.time, ds['total_kinetic_energy'], label=f'{label} ({tag})')
    summary_rows.append((label, nan_day, peak_ke, peak_day))

ax.set_xlabel('day')
ax.set_ylabel('total kinetic energy (log scale)')
ax.set_title('Filter/timestep comparison series: domain KE')
ax.legend(fontsize=7, loc='lower left')
plt.show()

print(f"{'variant':<45s} {'crash day':>10s} {'peak finite KE':>15s} {'day of peak':>12s}")
for label, nan_day, peak_ke, peak_day in summary_rows:
    crash_str = str(nan_day) if nan_day is not None else '-'
    print(f"{label:<45s} {crash_str:>10s} {peak_ke:>15.1f} {peak_day:>12d}")
""")

md("### Movies: filter/timestep variants")
for label, run_name in [
    ('Halved timestep (dt=2.5min)', 'lian_showman_t85_halfdt_1000day'),
    ('10x shorter tau', 'lian_showman_t85_shorttau_1000day'),
    ('Filter order 18', 'lian_showman_t85_highorder_1000day'),
    ('del^4 hyperdiffusion', 'lian_showman_t85_hdiff_1000day'),
]:
    md(f"**{label}**")
    code(f"show_movie('{run_name}')")

# ---------------------------------------------------------------------------
md(r"""
## 3.5. The fix: per-field hyperdiffusion (SPEEDY/jax-gcm style)

Investigation into `jax-gcm` (github.com/climate-analytics-lab/jax-gcm,
which wraps `dinosaur` as its dycore) found it applies **three independent**
hyperdiffusion filters — divergence, vorticity+humidity, temperature — each
with its own timescale and order, rather than one filter applied uniformly
to the whole state as every experiment above did. SPEEDY's defaults (which
jax-gcm reproduces): divergence del² at a short 2-hour timescale, vorticity
del⁴ at 12 hours, temperature del⁴ at 24 hours. Divergence is the field
most directly coupled to fast gravity-wave/numerical noise — physically
consistent with the section 2 diagnosis (eddy KE concentrated in the
lowest zonal wavenumbers at the highest latitudes, not a broad-spectrum
jet instability).

Implemented as `per_field_horizontal_diffusion_step_filter` in
`jupiter_gcm_utils.py` (dinosaur's own `filtering.horizontal_diffusion_filter`
tree-maps its scaling across *every* pytree leaf with a matching shape,
which is why only one uniform filter was ever used before — this instead
replaces only one named `State` field, leaving the rest untouched), plus
jax-gcm's global-mean-surface-pressure-conservation filter. New
`run_integration_chunked(filter_type='per_field_diffusion')` option, with
SPEEDY's Earth-tuned timescales as the (untuned-for-Jupiter) starting point.
""")

code(r"""
fixed = load_run('lian_showman_t85_perfield_filter_1000day')
fixed_nan_day = first_nonfinite_day(fixed)
fixed_peak_ke, fixed_peak_day = peak_finite_ke(fixed)
print('per-field filter run: first non-finite KE at day', fixed_nan_day)
print(f'peak (finite) KE = {fixed_peak_ke:.2f} at day {fixed_peak_day}')

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(fixed.time, fixed['total_kinetic_energy'], color='tab:green', label='per-field filter (this run)')
axes[0].plot(ref.time, ref['total_kinetic_energy'], color='tab:blue', alpha=0.6, label='reference (uniform filter)')
axes[0].set_xlabel('day'); axes[0].set_ylabel('total kinetic energy')
axes[0].set_title('KE: per-field filter vs. reference (linear scale)')
axes[0].legend()

deep_level = -1
fixed_deep_T = fixed['temperature'].isel(level=deep_level).mean(['lon', 'lat'])
axes[1].plot(fixed.time, fixed_deep_T, color='tab:green')
axes[1].set_xlabel('day'); axes[1].set_ylabel('temperature [K]')
axes[1].set_title(f'Per-field filter: deepest-level temperature (sigma={float(fixed.level.values[deep_level]):.3f})')
plt.tight_layout()
plt.show()
""")

md(r"""
**KE settles at ~73 (vs. the reference case's 1669 and still rising, at the
same day 1000) — genuinely converges, not just avoids crashing**: essentially
flat from day ~500 onward (72.4 -> 73.16 over the last 500 days). Deep
temperature equilibrates cleanly too (392K by day 300, 395K by day 500,
flat afterward) — a well-behaved spin-up to steady state, unlike the
reference case which was still climbing at day 1000 with no sign of
converging.
""")

code(r"""
# eddy KE and zonal-wavenumber spectrum, pole vs equator, at day 1000 --
# checking the actual pole mechanism is fixed, not just the aggregate KE
eke_fixed = eddy_kinetic_energy(fixed, -1).compute()
lat_vals = fixed.lat.values
pole_j = int(np.argmax(np.abs(lat_vals)))
equator_j = int(np.argmin(np.abs(lat_vals)))
eke_by_lat = eke_fixed.sum('level').values
print(f"eddy KE at pole (lat={lat_vals[pole_j]:.1f}): {eke_by_lat[pole_j]:.4g}")
print(f"eddy KE at equator (lat={lat_vals[equator_j]:.1f}): {eke_by_lat[equator_j]:.4g}")
print(f"pole/equator ratio: {eke_by_lat[pole_j] / eke_by_lat[equator_j]:.4f}  "
      f"(reference case: eddy KE dominated by the pole, not the equator)")

level_idx = int(np.argmin(np.abs(fixed.level.values - 0.5)))
u_snap = fixed['u'].isel(time=-1, level=level_idx).compute()
pole_spectrum = np.abs(np.fft.rfft(u_snap.isel(lat=pole_j).values))
equator_spectrum = np.abs(np.fft.rfft(u_snap.isel(lat=equator_j).values))

fig, ax = plt.subplots(figsize=(8, 4))
wavenumbers = np.arange(len(pole_spectrum))
ax.semilogy(wavenumbers, pole_spectrum, label=f'pole (lat={lat_vals[pole_j]:.1f})', marker='o', ms=3)
ax.semilogy(wavenumbers, equator_spectrum, label=f'equator (lat={lat_vals[equator_j]:.1f})', marker='o', ms=3)
ax.set_xlim(0, 20)
ax.set_xlabel('zonal wavenumber m')
ax.set_ylabel('|FFT(u)|')
ax.set_title('Per-field filter, day 1000: zonal wavenumber spectrum, pole vs. equator')
ax.legend()
plt.show()
""")

md(r"""
**Pole/equator eddy-KE ratio is 0.025 — the pole now has *less* eddy energy
than the equator**, the physically normal pattern (a real atmosphere's
eddies concentrate at mid-latitudes/equator, not the pole). This is a
complete reversal of the section 2 signature (eddy KE piling up at the
highest latitudes, dominated by m=1,2) — the specific mechanism diagnosed
there looks genuinely fixed, not just masked by brute-force damping
suppressing overall growth.
""")

md("### Movie: zonal wind, mid-level (sigma≈0.5) — fixed run")
code("show_movie('lian_showman_t85_perfield_filter_1000day')")

# ---------------------------------------------------------------------------
md(r"""
## 4. T213 and short stability-test runs

- `lian_showman_t213_1000day`: first overnight run at higher horizontal
  resolution (T213, dt=2min) — blew up earlier than T85, between day 200-250.
- `lian_showman_t85_stability_test`: a shorter (300-day) T85 run at the
  original settings, used to confirm the reference case's early behaviour
  before committing to the full 1000-day integration. Stable throughout its
  300-day window.
""")

code(r"""
for label, run_name in [('T213, 1000 day', 'lian_showman_t213_1000day'),
                          ('T85, 300 day stability test', 'lian_showman_t85_stability_test')]:
    ds = load_run(run_name)
    nan_day = first_nonfinite_day(ds)
    print(f'{label}: first non-finite KE at day {nan_day}')
""")

md("**T213, 1000 day**")
code("show_movie('lian_showman_t213_1000day')")
md("**T85, 300 day stability test**")
code("show_movie('lian_showman_t85_stability_test')")

md(r"""
### T213 retest with the per-field filter fix

T213 was the fastest-crashing configuration under the old uniform filter
(NaN by day ~200-250) — the key validation of whether section 3.5's fix
generalizes beyond T85, using the identical resolution/timestep as the
original crashing run and changing only the filter.
""")

code(r"""
t213_fixed = load_run('lian_showman_t213_perfield_filter_1000day')
t213_nan_day = first_nonfinite_day(t213_fixed)
print('T213 per-field filter run: first non-finite KE at day', t213_nan_day)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(t213_fixed.time, t213_fixed['total_kinetic_energy'], color='tab:green', label='T213, per-field filter')
ax.plot(fixed.time, fixed['total_kinetic_energy'], color='tab:orange', alpha=0.6, label='T85, per-field filter')
ax.set_xlabel('day'); ax.set_ylabel('total kinetic energy')
ax.set_title('Per-field filter: T213 vs. T85, both 1000 days')
ax.legend()
plt.show()

# eddy KE pole vs equator, day 1000
eke_t213 = eddy_kinetic_energy(t213_fixed, -1).compute()
lat_vals_t213 = t213_fixed.lat.values
pole_j = int(np.argmax(np.abs(lat_vals_t213)))
equator_j = int(np.argmin(np.abs(lat_vals_t213)))
eke_by_lat_t213 = eke_t213.sum('level').values
print(f"T213 eddy KE at pole: {eke_by_lat_t213[pole_j]:.4g}, at equator: {eke_by_lat_t213[equator_j]:.4g}, "
      f"ratio: {eke_by_lat_t213[pole_j] / eke_by_lat_t213[equator_j]:.4f}")
""")

md(r"""
**The original pole-concentrated failure mode is gone**: all 1000 days
finite (vs. NaN by day ~200-250 before), and the pole/equator eddy-KE ratio
at day 1000 (~0.016) shows the same non-pole-concentrated signature as T85
(0.025) and SpeedyWeather.jl (~0.007, section 7). But a single end-of-run
snapshot doesn't tell the whole story here — the domain-mean KE trajectory
(shown above) only tracks the aggregate, and the movie visibly develops
fine structure late in the run that's worth a closer look before calling
this simply "fixed."
""")

code(r"""
# eddy KE, pole and equator, as a function of time -- not just the day-1000 snapshot
t213_lat = t213_fixed.lat.values
t213_pole_j = int(np.argmax(np.abs(t213_lat)))
t213_equator_j = int(np.argmin(np.abs(t213_lat)))

t213_pole_ke, t213_equator_ke = [], []
for ti in range(len(t213_fixed.time)):
    eke_t = eddy_kinetic_energy(t213_fixed, ti).sum('level').compute().values
    t213_pole_ke.append(eke_t[t213_pole_j])
    t213_equator_ke.append(eke_t[t213_equator_j])

fig, ax = plt.subplots(figsize=(8, 4))
ax.semilogy(t213_fixed.time, t213_pole_ke, label='pole', marker='o', ms=3)
ax.semilogy(t213_fixed.time, t213_equator_ke, label='equator', marker='o', ms=3)
ax.set_xlabel('day'); ax.set_ylabel('eddy KE (summed over levels)')
ax.set_title('T213: eddy KE at pole vs. equator over the full run')
ax.legend()
plt.show()
""")

md(r"""
Both pole and equator eddy KE grow substantially in the back half of the
run — equator eddy KE alone rises roughly 50x between its day-600 minimum
and day 1000. The pole/equator *ratio* stays low throughout (so this isn't
a return of the original pole-concentrated mechanism), but there's a real,
substantial growth in overall eddy activity setting in around day
~650-700 that the single day-1000 snapshot undersells.
""")

code(r"""
# is this growth broadband (grid-scale noise) or concentrated in a few wavenumbers (a real wave)?
level_idx_t213 = int(np.argmin(np.abs(t213_fixed.level.values - 0.5)))
for day in [600, 800, 950, 1000]:
    t_idx = int(np.argmin(np.abs(t213_fixed.time.values - day)))
    u_snap = t213_fixed['u'].isel(time=t_idx, level=level_idx_t213).compute()
    spectrum = np.abs(np.fft.rfft(u_snap.isel(lat=t213_equator_j).values))
    high_frac = spectrum[20:].sum() / spectrum.sum()
    dominant = np.argsort(spectrum)[-5:][::-1]
    print(f"day {day}: high-wavenumber (m>20) fraction={high_frac:.3f}, dominant wavenumbers={dominant}")
""")

md(r"""
The growth is concentrated in **low** zonal wavenumbers (m=1-9 dominate
throughout; less than 8% of energy sits above m=20) — not the broadband,
high-wavenumber signature you'd expect from grid-scale/aliasing noise. And
critically: **the equivalent T85 run shows no such structure at all** —
its day-1000 snapshot is completely smooth and zonally symmetric, no eddy
field whatsoever. If this were a numerical artifact of the filter/timestep
combination, you'd expect it to appear at *both* resolutions, if anything
worse at the coarser one (less separation between the physical and grid
scales) — not to be absent at T85 and only appear once T213's finer grid
can resolve it. That pattern — resolution-dependent onset, low-wavenumber,
growing along the jet flanks rather than at the pole — is the more typical
signature of *actually resolving* a real baroclinic/barotropic instability
of the zonal jets than of numerical noise.

That's a plausible read, not a confirmed one. What this does *not* yet
rule out: the per-field filter's timescales are still SPEEDY's literal
Earth-tuned defaults (2h/12h/24h), never re-derived for Jupiter — it's
possible they're simply too weak at T213's finer grid spacing to fully
suppress a slower-growing numerical mode, and what's shown here is that
mode taking longer to emerge rather than a genuine physical instability.
Distinguishing these would need either a longer run (does it saturate, or
keep growing past day 1000?) or a resolution/filter-strength sweep at
T213 specifically. Worth flagging clearly rather than either dismissing it
as noise or claiming it's definitely real dynamics.
""")

md("**T213, 1000 day, per-field filter — day 600 (calm) vs. day 1000 (developed)**")
code(r"""
fig, axes = plt.subplots(2, 1, figsize=(10, 8))
level_idx_t213 = int(np.argmin(np.abs(t213_fixed.level.values - 0.5)))
for ax, day in zip(axes, [600, 1000]):
    t_idx = int(np.argmin(np.abs(t213_fixed.time.values - day)))
    u_frame = t213_fixed['u'].isel(time=t_idx, level=level_idx_t213).transpose('lat', 'lon').compute()
    vmax = float(np.nanpercentile(np.abs(u_frame.values), 99))
    pcm = ax.pcolormesh(t213_fixed.lon, t213_fixed.lat, u_frame.values, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
    fig.colorbar(pcm, ax=ax, label='u [m/s]')
    ax.set_title(f'T213 per-field filter, day {int(t213_fixed.time.values[t_idx])}, vmax={vmax:.2f}')
plt.tight_layout()
plt.show()
""")

md("**T213, 1000 day, per-field filter (fixed)**")
code("show_movie('lian_showman_t213_perfield_filter_1000day')")

# ---------------------------------------------------------------------------
md(r"""
## 5. Held-Suarez isolation experiment

Isolating forcing amplitude from `dinosaur`-specific dynamics: standard
(Earth-tuned) `HeldSuarezForcingSigma` at Jupiter's rotation/radius/gravity,
run at two forcing amplitudes (`dTy`, the equator-to-pole equilibrium
temperature contrast).
""")

code(r"""
hs_standard = load_run('held_suarez_jupiter_t85_1000day')       # dTy=60K, Earth default
hs_lowdty = load_run('held_suarez_jupiter_lowdty_t85_1000day')  # dTy=8K, matches LianShowman's own default

hs_standard_nan = first_nonfinite_day(hs_standard)
hs_lowdty_nan = first_nonfinite_day(hs_lowdty)
hs_standard_peak, hs_standard_peak_day = peak_finite_ke(hs_standard)
hs_lowdty_peak, hs_lowdty_peak_day = peak_finite_ke(hs_lowdty)
print(f'standard dTy=60K: crashes day {hs_standard_nan}, peak finite KE {hs_standard_peak:.1f} at day {hs_standard_peak_day}')
print(f'reduced  dTy=8K : crashes day {hs_lowdty_nan}, peak finite KE {hs_lowdty_peak:.1f} at day {hs_lowdty_peak_day}')

fig, ax = plt.subplots(figsize=(8, 4))
ax.semilogy(hs_standard.time, hs_standard['total_kinetic_energy'], label='dTy=60K (Earth default)')
ax.semilogy(hs_lowdty.time, hs_lowdty['total_kinetic_energy'], label='dTy=8K (Lian-Showman default)')
ax.set_xlabel('day')
ax.set_ylabel('total kinetic energy (log scale)')
ax.set_title('Held-Suarez @ Jupiter constants: forcing-amplitude sensitivity')
ax.legend()
plt.show()
""")

md(r"""
Standard forcing blows up even faster than Lian-Showman (~day 190) but with a
different signature — broadband (m=3-13), mid-latitude (~30-38°S) — plausibly
just Earth-tuned forcing amplitude being too strong for Jupiter's ~2.4x
faster rotation. The reduced-dTy case is fully stable through 1000 days, but
never reaches Lian-Showman's much more energetic circulation either, so this
doesn't cleanly prove the pole problem is forcing-independent — just that
weak-enough forcing never triggers it.
""")

md("**Standard dTy=60K**")
code("show_movie('held_suarez_jupiter_t85_1000day')")
md("**Reduced dTy=8K**")
code("show_movie('held_suarez_jupiter_lowdty_t85_1000day')")

# ---------------------------------------------------------------------------
md(r"""
## 6. `dinosaur` vs. Isca numerics

Both dycores use the same underlying vorticity-divergence primitive-equation
formulation (Bourke/Hoskins-Simmons technique), and *neither* has a dedicated
polar filter. The likely explanation for Isca's robustness is structural,
not an explicit fix:

| | `dinosaur` | Isca |
|---|---|---|
| Time stepping | single-step, 4-stage IMEX-RK (`imex_rk_sil3`, Whitaker & Kar 2013) | leapfrog + semi-implicit (α=0.5) + Robert-Asselin filter |
| Structural damping | none — relies entirely on the configured spectral filter | Robert filter gives continuous extra dissipation as a side effect of the time-stepping scheme itself |
| Horizontal diffusion | configurable exponential filter or del⁴ hyperdiffusion (tried both) | del⁴ hyperdiffusion (its only mechanism, since it doesn't have the RK-filter option) |
| 1/cos²θ terms | pervasive in `primitive_equations.py` (`compute_diagnostic_state_sigma`, `kinetic_energy_tendency`, `curl_and_div_tendencies`) + `held_suarez.py`'s own Rayleigh drag | recovers u,v via `u·cos(lat)`/`v·cos(lat)`, divides by `cos(lat)` (not squared) only once; a `divide_by_cos2` utility exists but is dead code |

None of the filter variants tried in section 3 fixed the blow-up — every one
made it happen *faster*. That, plus the Held-Suarez result in section 5,
points toward the missing structural damping (leapfrog+Robert vs. bare RK)
as the more likely explanation than the `cos²θ` formulation difference alone,
though this hasn't been conclusively isolated — see open questions below.
""")

# ---------------------------------------------------------------------------
md(r"""
## 7. SpeedyWeather.jl: independent comparison

A second, independent GCM code (Julia, its own spectral dycore, its own
time-stepping) run at the same Jupiter constants and truncation, to help
separate a `dinosaur`-specific numerical bug from a more general
spectral-GCM-at-Jupiter-rotation issue.

**Getting a working Jupiter config took four attempts**, and every failure
mode was informative:

1. **Default setup** (`EarthOrography`, default Jablonowski-Williamson
   initial conditions, default `EarthDryAtmosphere`, only the *planet*
   overridden to Jupiter's radius/rotation/gravity) — every forcing variant
   tried (standard dTy=60K Held-Suarez, reduced dTy=8K, Lian-Showman) hit
   `NaN or Inf detected` at the *identical* time step 51 (day 7), regardless
   of forcing amplitude or type. That forcing-independence was the first clue
   this wasn't a physical instability at all.
   - Note: SpeedyWeather's own NaN check (`nan_detection!`) only warns
     **once** and stops checking afterward — a clean "done" print at the end
     of a run is *not* evidence the run stayed valid; the state may have
     been NaN-contaminated from the first warning on. Learned this the hard
     way, initially misreported the reduced-dTy case as a success.
2. **`NoOrography` + `StartFromRest`** (physically correct for a gas giant,
   and a calmer start than the baroclinic-wave test) — made it *worse*,
   crashing by day 1 with absurd KE (~10²²). Ruled out the initial condition
   as the cause.
3. **Jupiter-correct `atmosphere`** (`heat_capacity=13e3`, `κ=0.29`,
   `reference_pressure=25e5` — matching `dinosaur/scales.py`, previously left
   at Earth's defaults despite the planet override) — reduced the blow-up
   magnitude (~10¹⁵) but still crashed at the same early step. Progress, not
   a fix.
4. **Explicit small timestep** — reading `Leapfrog`'s source
   (`SpeedyWeather.jl/time_stepping/steppers/leapfrog.jl`) showed its
   auto-selected timestep is a purely *geometric* scaling
   (`Δt_at_T32 × resolution × planet-radius`) with **no dependence on the
   atmosphere's thermodynamic properties at all**. It correctly scaled up
   for Jupiter's ~11x larger radius, but had no way to know step 3's fix
   introduced much faster gravity waves (Jupiter's specific gas constant is
   ~13x Earth's), so the auto-selected ~3 hour timestep was a CFL violation
   once the atmosphere was actually correct — and a CFL violation doesn't
   care what's forcing the temperature field, which is exactly why every
   case died at the same step regardless of forcing. Setting
   `time_stepping=Leapfrog(spectral_grid; Δt_at_T32=Second(70))` (landing on
   an actual runtime dt of 25s) **finally ran both cases cleanly through the
   full 20 days.**

**Working configuration**: `orography=NoOrography`,
`initial_conditions=StartFromRest`, Jupiter-matched `atmosphere`, explicit
small `time_stepping`, plus a local GPU fix for `LinearDrag` (a genuine
SpeedyWeather.jl bug — its broadcast-based implementation triggers illegal
GPU scalar indexing; fixed with a `launch!`/`@kernel` implementation
matching its sibling drag types) and a custom `KETracker` callback for
per-step domain-mean KE, since neither this nor SpeedyWeather's own NaN
check gives a usable diagnostic on its own. Full script:
`speedyweather_jupiter/jupiter_comparison_run.jl`.
""")

md(r"""
Both cases (20-day smoke test) ran cleanly with KE finite throughout, and a
follow-up **full 1000-day Lian-Showman run with real NetCDF output**
(`speedyweather_jupiter/lian_showman_long_run.jl`, daily u/v/temp/pres
snapshots) completed successfully — analyzed here from the actual saved
field data, not the live process summary alone.
""")

code(r"""
sw = xr.open_dataset('../../../../speedyweather_jupiter/runs/run_lian_showman_t85_long_0001/output.nc')
sw_ke = (0.5 * (sw['u']**2 + sw['v']**2)).mean(['lon', 'lat', 'layer']).compute()
sw_finite = np.isfinite(sw_ke.values)
print('SpeedyWeather Lian-Showman, 1000 days: all finite =', bool(sw_finite.all()))
print(f"KE: day 0 = {float(sw_ke.isel(time=0)):.2f}, day 100 = {float(sw_ke.isel(time=100)):.2f}, "
      f"day 500 = {float(sw_ke.isel(time=500)):.2f}, day 1000 = {float(sw_ke.isel(time=1000)):.2f}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(sw.time, sw_ke, color='tab:purple')
ax.set_xlabel('date')
ax.set_ylabel('domain-mean KE')
ax.set_title('SpeedyWeather.jl Lian-Showman, T85, 1000 days')
plt.show()
""")

code(r"""
# eddy KE, pole vs equator, day 1000 -- same diagnostic as section 3.5
sw_u = sw['u'].isel(time=-1)
sw_v = sw['v'].isel(time=-1)
sw_u_eddy = sw_u - sw_u.mean('lon')
sw_v_eddy = sw_v - sw_v.mean('lon')
sw_eke_by_lat = (0.5 * (sw_u_eddy**2 + sw_v_eddy**2)).mean('lon').sum('layer').compute().values
sw_lat = sw.lat.values
sw_pole_j = int(np.argmax(np.abs(sw_lat)))
sw_equator_j = int(np.argmin(np.abs(sw_lat)))
print(f"eddy KE at pole (lat={sw_lat[sw_pole_j]:.1f}): {sw_eke_by_lat[sw_pole_j]:.4g}")
print(f"eddy KE at equator (lat={sw_lat[sw_equator_j]:.1f}): {sw_eke_by_lat[sw_equator_j]:.4g}")
print(f"pole/equator ratio: {sw_eke_by_lat[sw_pole_j] / sw_eke_by_lat[sw_equator_j]:.4f}")
""")

md(r"""
**No pole-instability signature at any point checked** — the pole/equator
eddy-KE ratio at day 1000 is ~0.007, even lower (more "normal") than the
fixed `dinosaur` run's 0.025. SpeedyWeather's Lian-Showman case never shows
`dinosaur`'s original failure mode.

**But KE is still gently rising at day 1000, not fully converged** — roughly
83 at day 700 climbing to ~121 by day 1000, a slow, noisy but fairly steady
upward trend over the last 300 days. This is a genuinely different situation
from `dinosaur`'s *original* pole-driven runaway, though: there's no sign of
acceleration, no pole concentration, and the timescale is consistent with
ordinary physical spin-up given `LianShowman`'s very long deep-atmosphere
relaxation time (400 days by default) — plausibly just still spinning up
toward equilibrium rather than heading anywhere pathological. Worth an even
longer run to confirm full convergence, but on the evidence so far this
looks like slow physical adjustment, not a second instability.
""")

md("**Movie: zonal wind, mid-level — SpeedyWeather.jl, T85, 1000 days**")
code(r"""
from IPython.display import HTML
HTML('<video width="700" controls><source src="movies/speedyweather_lian_showman_t85_1000day_u.mp4" type="video/mp4"></video>')
""")

# ---------------------------------------------------------------------------
md(r"""
## 8. Zonal-mean structure: dinosaur vs. SpeedyWeather.jl, T85 vs. T213

Zonal-mean zonal wind, zonal-mean temperature, and the zonal-mean
equilibrium temperature `LianShowman`/`LianShowmanForcing` is relaxing
towards (identical formula and parameters on both codebases, computed
directly from each run's own saved pressure field, not just a nominal
p₀-based profile) — each averaged over the last 200 days (days 800-1000)
of the respective 1000-day run. Color scales are matched within each
column (u / T / Teq) across all three rows for direct comparison.
""")

code(r"""
def lian_showman_teq(p_pa, lat_rad):
    # Lian & Showman equilibrium temperature, matching dinosaur's
    # LianShowmanForcing and the SpeedyWeather.jl LianShowman port exactly
    # (same formula, same default parameters). p_pa in Pa, lat_rad in
    # radians; both broadcast.
    const_t, const_theta = 140.0, 155.5
    p_crossover, p_low_taper, p_high_taper = 0.95e5, 0.4e5, 1.5e5
    dTy, kappa = 8.0, 0.29

    x_high, x_low = np.log(p_high_taper), np.log(p_low_taper)
    rhs_low = np.log(const_t) + kappa * np.log(p_crossover)
    rhs_high = np.log(const_theta)
    taper_matrix = np.array([
        [x_high**3, x_high**2, x_high, 1.0],
        [3 * x_high**2, 2 * x_high, 1.0, 0.0],
        [x_low**3, x_low**2, x_low, 1.0],
        [3 * x_low**2, 2 * x_low, 1.0, 0.0],
    ])
    taper_rhs = np.array([rhs_high, 0.0, rhs_low - kappa * x_low, -kappa])
    c = np.linalg.solve(taper_matrix, taper_rhs)

    log_p = np.log(p_pa)
    background = np.where(
        p_pa <= p_low_taper, const_t,
        np.where(
            p_pa >= p_high_taper, const_theta * (p_pa / p_crossover) ** kappa,
            np.exp(c[0] * log_p**3 + c[1] * log_p**2 + c[2] * log_p + c[3]) * (p_pa / p_crossover) ** kappa,
        ),
    )
    return background + dTy * np.cos(lat_rad) ** 2
""")

code(r"""
# --- T85 dinosaur ---
d_t85_sigma = fixed.level.values
d_t85_lat = fixed.lat.values
window = fixed.time.values >= (fixed.time.values.max() - 200)
sub = fixed.isel(time=window)
d_t85_u = sub['u'].mean(['lon', 'time']).compute()
d_t85_temp = sub['temperature'].mean(['lon', 'time']).compute()
d_t85_ps = sub['surface_pressure'].mean('time').compute()  # (lon, lat), Pa
d_t85_p = d_t85_sigma[:, None] * d_t85_ps.mean('lon').values[None, :]  # (level, lat)
d_t85_teq = lian_showman_teq(d_t85_p, np.deg2rad(d_t85_lat)[None, :])

# --- T213 dinosaur ---
d_t213_sigma = t213_fixed.level.values
d_t213_lat = t213_fixed.lat.values
window = t213_fixed.time.values >= (t213_fixed.time.values.max() - 200)
sub = t213_fixed.isel(time=window)
d_t213_u = sub['u'].mean(['lon', 'time']).compute()
d_t213_temp = sub['temperature'].mean(['lon', 'time']).compute()
d_t213_ps = sub['surface_pressure'].mean('time').compute()
d_t213_p = d_t213_sigma[:, None] * d_t213_ps.mean('lon').values[None, :]
d_t213_teq = lian_showman_teq(d_t213_p, np.deg2rad(d_t213_lat)[None, :])

# --- T85 SpeedyWeather ---
sw_sigma = sw.layer.values
sw_lat_vals = sw.lat.values
window = sw.time.values >= (sw.time.values.max() - np.timedelta64(200, 'D'))
sub = sw.isel(time=window)
sw_u = sub['u'].mean(['lon', 'time']).transpose('layer', 'lat').compute()
sw_temp = sub['temp'].mean(['lon', 'time']).transpose('layer', 'lat').compute() + 273.15  # degC -> K
sw_ps_pa = sub['pres'].mean('time').compute() * 100.0  # hPa -> Pa
sw_p = sw_sigma[:, None] * sw_ps_pa.mean('lon').values[None, :]
sw_teq = lian_showman_teq(sw_p, np.deg2rad(sw_lat_vals)[None, :])

print('shapes ok:', d_t85_u.shape, d_t213_u.shape, sw_u.shape)
""")

code(r"""
rows = [
    ('dinosaur, T85', d_t85_lat, d_t85_sigma, d_t85_u.values, d_t85_temp.values, d_t85_teq),
    ('SpeedyWeather.jl, T85', sw_lat_vals, sw_sigma, sw_u.values, sw_temp.values, sw_teq),
    ('dinosaur, T213', d_t213_lat, d_t213_sigma, d_t213_u.values, d_t213_temp.values, d_t213_teq),
]

u_max = max(np.nanmax(np.abs(r[3])) for r in rows)
t_min = min(np.nanmin(r[4]) for r in rows)
t_max = max(np.nanmax(r[4]) for r in rows)
teq_min = min(np.nanmin(r[5]) for r in rows)
teq_max = max(np.nanmax(r[5]) for r in rows)
sigma_min = min(np.min(r[2]) for r in rows)
sigma_max = max(np.max(r[2]) for r in rows)
diff_max = max(np.nanmax(np.abs(r[4] - r[5])) for r in rows)

fig, axes = plt.subplots(3, 4, figsize=(19, 12), sharex=True)
col_titles = [
    'zonal-mean u [m/s]', 'zonal-mean temperature [K]', 'zonal-mean equilibrium temperature [K]',
    'zonal-mean T - Teq [K]',
]

for row_idx, (label, lat, sigma, u, temp, teq) in enumerate(rows):
    panels = [
        (u, 'RdBu_r', -u_max, u_max),
        (temp, 'inferno', t_min, t_max),
        (teq, 'inferno', teq_min, teq_max),
        (temp - teq, 'RdBu_r', -diff_max, diff_max),
    ]
    for col_idx, (field, cmap, vmin, vmax) in enumerate(panels):
        ax = axes[row_idx, col_idx]
        pcm = ax.pcolormesh(lat, sigma, field, cmap=cmap, vmin=vmin, vmax=vmax, shading='auto')
        ax.set_ylim(sigma_max, sigma_min)  # shared range across all panels (also inverts: small sigma at top)
        if row_idx == 0:
            ax.set_title(col_titles[col_idx])
        if col_idx == 0:
            ax.set_ylabel(f'{label}\nsigma (log scale)')
        if row_idx == 2:
            ax.set_xlabel('latitude [deg]')
        fig.colorbar(pcm, ax=ax, shrink=0.85)

plt.tight_layout()
plt.show()
""")

md(r"""
Vertical axis is linear in sigma here (previously log — switched on request).
This spreads out the deep atmosphere at the expense of compressing
`dinosaur`'s finely-resolved upper levels (sigma spans 8e-6 to ~0.92, so
everything above sigma~0.05 or so is visually a thin sliver at the top of
each panel now) — keep the earlier log-axis version in mind if the upper
atmosphere's structure matters for a given question.

Averaging window is days 800-1000 for all three — worth keeping in mind for
T213 specifically, given section 4's finding that this is exactly the
window where its jet-flank eddy activity is actively growing, so its
zonal-mean state here isn't necessarily fully settled the way T85's is.

**T - Teq (4th column):** all three runs sit close to their equilibrium
profile almost everywhere (small, structured residuals, not large offsets)
— confirming section 8's "still gently rising KE" for SpeedyWeather isn't
because the *temperature* field is far from equilibrium; whatever is still
adjusting is more dynamical (circulation) than thermal.

### Is `LianShowman` really configured identically on both codebases?

The forcing itself, yes — same equations, same default parameters
(`σb=0.8`, `ΔTy=8K`, `const_t=140K`, `const_theta=155.5K`,
`p_crossover`/`p_low_taper`/`p_high_taper`, relaxation timescales), ported
term-for-term. But the *surrounding numerical environment* is not the same,
and this is likely the real explanation for SpeedyWeather's much stronger
jet (and for it never showing `dinosaur`'s original pole instability in
the first place):

- **Vertical levels**: `dinosaur` uses 60 levels, log-spaced in sigma
  (heavily concentrated near the top); SpeedyWeather uses 8 evenly-spaced
  sigma layers. Already known, visible directly in this figure's y-axis.
- **SpeedyWeather has its own always-on hyperdiffusion, entirely separate
  from anything set up for this comparison.** `PrimitiveDryModel`'s
  `horizontal_diffusion` component defaults to del⁸ at a 4-hour timescale
  for vorticity/temperature, and a *separately configured, stronger* del⁸
  at a 1-hour timescale for divergence specifically — independently
  implementing the exact same "damp divergence much harder" principle
  ported into `dinosaur` from jax-gcm in section 3.5, except SpeedyWeather
  had it built in the whole time. It also tapers divergence's damping
  order down near the model top as an explicit gravity-wave sponge layer.
  None of this was touched or even known about until checked just now —
  the two codebases were never running comparably-damped dynamics, only
  identically-configured forcing on top of very differently damped cores.
- **Time-stepping**: `dinosaur`'s single-step IMEX-RK vs. SpeedyWeather's
  Leapfrog + Robert/Williams filter — noted back in section 6, still
  unresolved as a contributing factor.
- **Grid resolution: this one *is* genuinely matched.** SpeedyWeather's
  internal grid is a reduced `OctahedralGaussianGrid` (fewer points per
  ring near the poles) at `truncation=85`, different in type from
  `dinosaur`'s full/regular Gaussian grid — but its NetCDF *output* is
  regridded to the full-grid equivalent, and that output grid (256×128)
  matches `dinosaur`'s T85 output exactly.

### Consistency checks: pressure orientation, thermal timescale units, dynamics strength

The 4th column above raises a real question: why does temperature sit so
close to Teq almost everywhere, in all three runs? Three candidate
explanations are worth ruling in or out directly rather than by inspection:
a flipped/mislabeled pressure axis, a thermal-relaxation timescale that's
actually shorter than intended (a units bug), or genuinely weak dynamics
(too little eddy/circulation activity to advect temperature away from
radiative equilibrium in the first place). Checked in that order.
""")

code(r"""
# --- pressure-axis orientation ---
for label, sigma in [
    ('dinosaur T85', d_t85_sigma), ('dinosaur T213', d_t213_sigma), ('SpeedyWeather T85', sw_sigma),
]:
    print(f"{label:20s} sigma: min={sigma.min():.3e}  max={sigma.max():.4f}  n={sigma.size:3d}  "
          f"monotonic increasing = {bool(np.all(np.diff(sigma) > 0))}")

print()
print("Index 0 = top of atmosphere (smallest sigma) in every run -- consistent ordering, no flip.")
print()

# top vs. bottom temperature: should bracket ~140K (isothermal upper atmosphere, const_t)
# at the top and a much hotter deep-adiabat value at the bottom, never reversed
for label, temp, sigma in [
    ('dinosaur T85', d_t85_temp.values, d_t85_sigma),
    ('dinosaur T213', d_t213_temp.values, d_t213_sigma),
    ('SpeedyWeather T85', sw_temp.values, sw_sigma),
]:
    print(f"{label:20s} T[top]={np.nanmean(temp[0]):6.1f} K (sigma={sigma[0]:.3e})   "
          f"T[bottom]={np.nanmean(temp[-1]):6.1f} K (sigma={sigma[-1]:.3f})")
""")

md(r"""
No flip in either codebase: sigma increases monotonically with array index
(top to bottom) in all three runs, and temperature increases with depth as
expected from the Lian-Showman profile (isothermal ~140-150K aloft, hot
deep adiabat below) in all three. The one real bug found while checking
this: `dinosaur`'s `LianShowmanForcing` docstring itself mislabeled the
`p <= p_low_taper` branch as the "isothermal deep interior" — it's the
*upper* atmosphere (low pressure = high altitude); the formula was always
correct, only the docstring had it backwards. Fixed directly in
`held_suarez.py`.
""")

code(r"""
# --- thermal relaxation timescale: units and regime ---
p0_approx = float(d_t85_ps.mean())
sigma_b = 0.8
p_sigma_b_bar = sigma_b * p0_approx / 1e5
print(f"sigma_b=0.8 boundary sits at p ~= {p_sigma_b_bar:.1f} bar (both codebases).")
print("1 bar is far above (lower pressure than) that boundary, so it is squarely in the")
print("'free atmosphere' branch on both sides: kt = ka = 1/(40 days), nowhere near the")
print("sigma_b cutoff into the 400-day deep-relaxation regime.")
print()
print("dinosaur:        ka = physics_specs.nondimensionalize(1 / (40 * scales.units.day))")
print("SpeedyWeather.jl: k_a = 1 / Second(Day(40)).value  ->  1 / 3,456,000 s")
print("Both resolve to the same 40-day e-folding time; no units mismatch found.")
""")

md(r"""
**Thermal timescale: not the explanation.** At 1 bar, both codebases use
the same 40-day free-atmosphere relaxation rate, converted from `Day(40)`
via completely standard unit machinery on each side (`physics_specs`'s
quantity system in `dinosaur`, `Second(Day(40))` in SpeedyWeather.jl) — no
accidental extra factor, no day/second mixup, and nowhere near the
sigma_b=0.8 cutoff where the code switches to the much faster near-surface
rate. A 40-day relaxation is long compared to Jupiter's ~10-hour rotation
period, so a short timescale forcing temperature back to Teq before
dynamics can act on it is not what's happening here.
""")

code(r"""
# --- dynamics strength: eddy vs. zonal-mean kinetic energy, final saved day ---
def eddy_ke_fraction(ds, uvar='u', vvar='v'):
    u = ds[uvar].isel(time=-1)
    v = ds[vvar].isel(time=-1)
    u_bar = u.mean('lon')
    v_bar = v.mean('lon')
    zonal_mean_ke = float((0.5 * (u_bar**2 + v_bar**2)).sum().compute())
    eddy_ke = float((0.5 * ((u - u_bar)**2 + (v - v_bar)**2)).mean('lon').sum().compute())
    return zonal_mean_ke, eddy_ke

sw_clean = xr.open_dataset('../../../../speedyweather_jupiter/runs/run_lian_showman_t85_long_cleanic_0001/output.nc')

print(f"{'run':30s} {'zonal-mean KE':>15s} {'eddy KE':>12s} {'eddy fraction':>14s}")
for label, ds in [('dinosaur, T85', fixed), ('dinosaur, T213', t213_fixed),
                   ('SpeedyWeather.jl, T85 (bad IC)', sw),
                   ('SpeedyWeather.jl, T85 (clean IC)', sw_clean)]:
    zke, eke = eddy_ke_fraction(ds)
    frac = eke / (zke + eke)
    print(f"{label:30s} {zke:15.1f} {eke:12.2f} {frac:14.4f}")
""")

md(r"""
**This is the real answer.** `dinosaur` T85's eddy kinetic energy is
essentially zero — about 0.0003% of total KE at day 1000, i.e. the flow is
almost perfectly axisymmetric. There is no meaningful eddy/circulation
activity left to advect temperature away from radiative equilibrium, which
directly explains why T85's T-Teq residual is so small: it isn't that the
model is being pulled back to Teq unusually fast, it's that almost nothing
is pushing it away in the first place. T213 has some eddy activity (~1.1%,
consistent with section 4's jet-flank eddies growing after day ~650), but
still an order of magnitude less than SpeedyWeather.jl's ~19%, which shows
a genuinely active, turbulent circulation.

This points squarely at the per-field hyperdiffusion filter from section
3.5 as the actual cause, not a units or indexing bug. It cured the pole
instability, but its timescales (div 2h / vor 12h / temp 24h) are SPEEDY's
literal Earth defaults, never re-derived for Jupiter — section 9 already
flagged this as untuned, and this eddy-KE number turns that into a
concrete, quantified problem rather than a caveat: at T85 the filter looks
like it's damping out essentially all baroclinic/eddy activity, not just
the runaway mode near the pole. The natural next question is exactly *how*
it's over-damping things — checked directly below, since (as it turns out)
"loosen the timescale" is not quite the right fix.

**Clean-IC re-run result (resolves section 17's "decisive next step"), see
the fourth row of the table below:** re-running SpeedyWeather.jl from a
Jupiter-consistent isothermal initial condition
(`speedyweather_jupiter/lian_showman_long_run_clean_ic.jl`) instead of the
Earth-Jablonowski default drops its day-1000 eddy fraction from ~19% to
~14% — a real reduction, so the bad IC was not purely irrelevant. But 14%
is nowhere near collapsing to `dinosaur`/Isca's ~0.003%-1% range. **The
premise this investigation started from is therefore only partly
overturned**: SpeedyWeather.jl's strong eddy activity was *not* simply an
artifact of a broken initial condition, and the question of why three
independently-implemented codes (both `dinosaur` filter variants and Isca)
stay essentially laminar at T85 while SpeedyWeather.jl — with a proper
Jupiter IC — sustains substantial eddy activity is still open. Per
Stephen's explicit de-prioritization of the SpeedyWeather.jl thread, this
is being recorded as an honest open finding rather than chased further
right now; see the updated section 17 bullet.
""")

md(r"""
### Hyperdiffusion order comparison: timescale isn't the whole story

Comparing tau values at face value is misleading, because the three codes
don't just differ in their nominal timescale — they differ in *filter
order* (del², del⁴, del⁸), and order controls how far the damping reaches
down from the truncation wavenumber into large, physically meaningful
scales. All three codes normalize so that the *truncation* wavenumber
decays with the stated tau; what matters for eddies is the *effective*
e-folding time at a much lower wavenumber (l~10-20, a plausible
baroclinic-eddy/jet-instability scale), which depends heavily on order.

Isca's own default is `damping_order=2` (del⁴, `spectral_dynamics_nml`);
the Isca comparison run configured for section 8 above uses
`damping_order=4` (del⁸, following `jup_hs_scaling.py`'s convention),
applied uniformly to divergence/vorticity/temperature via a single
`damping_coeff` (default 1.15740741e-4 /s ≈ 1/2.4h) since no per-field
override was set. SpeedyWeather's `HyperDiffusion` uses del⁸ (`power=4`)
for everything too, with a resolution-scaled timescale
(`time_scale * (32/truncation)^resolution_scaling`, `resolution_scaling=1`
by default) — at T85 that shortens its nominal 4h/1h defaults to
~1.5h/~23min. `dinosaur`'s per-field filter is the outlier on order: del²
for divergence, del⁴ for vorticity/temperature — both lower than every
other configuration compared here.
""")

code(r"""
# Effective e-folding damping timescale at wavenumber l, given a filter
# normalized so the *truncation* wavenumber (n_max) decays with e-folding
# time tau_trunc at the stated order/power. All three codes use the same
# normalized-eigenvalue convention (eigenvalue(l)/eigenvalue(n_max))^order,
# modulo dinosaur/Isca's -l(l+1) vs. SpeedyWeather's 1-based -l(l-1).
n_max = 85  # T85, all three codes

def tau_eff_dinosaur(tau_trunc_hours, order, l):
    ratio = (n_max * (n_max + 1)) / (l * (l + 1))
    return tau_trunc_hours * ratio**order

def tau_eff_speedyweather(nominal_tau_hours, power, l, resolution_scaling=1,
                           truncation=85, ref_truncation=32):
    tau_trunc = nominal_tau_hours * (ref_truncation / truncation)**resolution_scaling
    ratio = (n_max * (n_max - 1)) / (l * (l - 1))
    return tau_trunc * ratio**power, tau_trunc

def tau_eff_isca(tau_trunc_hours, order, l):
    # spectral_damping_mod, damping_option='resolution_dependent' (Isca's
    # default): damping = damping_coeff * (eigen/eigen_truncation)**order.
    ratio = (n_max * (n_max + 1)) / (l * (l + 1))
    return tau_trunc_hours * ratio**order

def fmt_tau(hours):
    days = hours / 24
    if days > 3650:
        return f'{days / 365.25:.3g} yr'
    elif days > 2:
        return f'{days:.3g} d'
    else:
        return f'{hours:.3g} h'

wavenumbers = [40, 20, 10, 6]
configs = [
    ('divergence',  'dinosaur (order=1, del^2)',            lambda l: tau_eff_dinosaur(2, 1, l),                    2),
    ('divergence',  'SpeedyWeather (power=4, del^8)',        lambda l: tau_eff_speedyweather(1, 4, l)[0],            tau_eff_speedyweather(1, 4, 85)[1]),
    ('divergence',  'Isca default (order=2, del^4)',         lambda l: tau_eff_isca(2.4, 2, l),                      2.4),
    ('divergence',  'Isca as configured (order=4, del^8)',   lambda l: tau_eff_isca(2.4, 4, l),                      2.4),
    ('vorticity',   'dinosaur (order=2, del^4)',             lambda l: tau_eff_dinosaur(12, 2, l),                   12),
    ('vorticity',   'SpeedyWeather (power=4, del^8)',        lambda l: tau_eff_speedyweather(4, 4, l)[0],            tau_eff_speedyweather(4, 4, 85)[1]),
    ('vorticity',   'Isca as configured (order=4, del^8)',   lambda l: tau_eff_isca(2.4, 4, l),                      2.4),
    ('temperature', 'dinosaur (order=2, del^4)',             lambda l: tau_eff_dinosaur(24, 2, l),                   24),
    ('temperature', 'SpeedyWeather (power=4, del^8)',        lambda l: tau_eff_speedyweather(4, 4, l)[0],            tau_eff_speedyweather(4, 4, 85)[1]),
    ('temperature', 'Isca as configured (order=4, del^8)',   lambda l: tau_eff_isca(2.4, 4, l),                      2.4),
]

print(f"{'field':12s} {'code (order)':38s} {'tau@l=85':>10s}", *[f'tau@l={l}'.rjust(12) for l in wavenumbers])
for field, label, fn, tau_trunc in configs:
    vals = [fmt_tau(fn(l)) for l in wavenumbers]
    print(f"{field:12s} {label:38s} {fmt_tau(tau_trunc):>10s}", *[v.rjust(12) for v in vals])
""")

code(r"""
l_range = np.arange(2, 86)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(l_range, [tau_eff_dinosaur(2, 1, l) / 24 for l in l_range],
        label='dinosaur divergence (del^2, 2h)', color='tab:blue')
ax.plot(l_range, [tau_eff_dinosaur(12, 2, l) / 24 for l in l_range],
        label='dinosaur vorticity (del^4, 12h)', color='tab:blue', linestyle='--')
ax.plot(l_range, [tau_eff_speedyweather(1, 4, l)[0] / 24 for l in l_range],
        label='SpeedyWeather divergence (del^8)', color='tab:purple')
ax.plot(l_range, [tau_eff_isca(2.4, 4, l) / 24 for l in l_range],
        label='Isca as configured (del^8, all fields)', color='tab:green')
ax.plot(l_range, [tau_eff_isca(2.4, 2, l) / 24 for l in l_range],
        label='Isca default (del^4, all fields)', color='tab:green', linestyle='--')
ax.axvline(20, color='gray', lw=0.7, linestyle=':')
ax.text(21, 2e-2, 'l~20\n(eddy-relevant)', fontsize=8, color='gray')
ax.set_yscale('log')
ax.set_xlabel('total wavenumber l')
ax.set_ylabel('effective e-folding damping timescale [days]')
ax.set_title('Hyperdiffusion: effective damping timescale vs. wavenumber, T85')
ax.legend(fontsize=8, loc='upper right')
ax.grid(alpha=0.3, which='both')
plt.tight_layout()
plt.show()
""")

md(r"""
**Order dominates over nominal tau.** At the truncation wavenumber (l=85)
`dinosaur`'s timescales are actually *longer* — nominally weaker — than
SpeedyWeather's resolution-scaled values, so a naive tau comparison would
suggest `dinosaur`'s filter is the gentler one. But at l=20 — a plausible
jet/baroclinic-instability scale — `dinosaur`'s del² divergence filter
gives a **35-hour** effective e-folding time, while every del⁴/del⁸
alternative here (SpeedyWeather, Isca default, Isca as configured) gives
**weeks to years**. At l=10 the gap widens further: `dinosaur` divergence
still damps on a **5.5-day** timescale, versus **centuries to millennia**
for the higher-order schemes. Vorticity/temperature show the same pattern,
just less extremely, since `dinosaur`'s del⁴ there is only one order below
the del⁸ alternatives rather than three.

This makes the mechanism much more specific than "the filter is too
strong": `dinosaur`'s divergence filter was deliberately built low-order
(del²) to reach and kill fast grid-scale/gravity-wave noise near the pole
— the thing that actually fixed the original instability — but del² isn't
scale-selective enough to leave l~10-20 alone while doing that. It's
damping genuine large-scale divergent/ageostrophic motion on a timescale
comparable to a Jupiter day, which is exactly the kind of motion
baroclinic eddies need to grow. SpeedyWeather's and Isca's del⁴-del⁸
divergence filters don't have this problem at any tau tested here, because
their much steeper wavenumber falloff concentrates the damping almost
entirely at the truncation scale.

**Refined recommendation (tested below): raise the divergence filter's
*order* (del² → del⁴ or higher) rather than lengthening its timescale** —
that keeps truncation-scale damping just as aggressive (arguably more so,
since a higher-order filter can use a *shorter* nominal tau and still
leave l~20 untouched) while removing the collateral damping of
eddy-relevant scales.
""")

code(r"""
iscalike = load_run('lian_showman_t85_iscalike_filter_1000day')
iscalike_ke = iscalike['total_kinetic_energy'].values
print('all finite:', bool(np.isfinite(iscalike_ke).all()))
print(f"KE: day 10={iscalike_ke[0]:.2f}, day 200={iscalike_ke[19]:.2f}, "
      f"day 500={iscalike_ke[49]:.2f}, day 1000={iscalike_ke[-1]:.2f}")

u_il = iscalike['u'].isel(time=-1)
v_il = iscalike['v'].isel(time=-1)
u_il_bar, v_il_bar = u_il.mean('lon'), v_il.mean('lon')
zke_il = float((0.5 * (u_il_bar**2 + v_il_bar**2)).sum().compute())
eke_il = float((0.5 * ((u_il - u_il_bar)**2 + (v_il - v_il_bar)**2)).mean('lon').sum().compute())
print(f"day 1000: zonal-mean KE={zke_il:.2f}, eddy KE={eke_il:.4f}, "
      f"eddy fraction={eke_il / (zke_il + eke_il):.6f}")

eke_by_lat_il = (0.5 * ((u_il - u_il_bar)**2 + (v_il - v_il_bar)**2)).mean('lon').sum('level').compute().values
pole_j = int(np.argmax(np.abs(iscalike.lat.values)))
eq_j = int(np.argmin(np.abs(iscalike.lat.values)))
print(f"pole/equator eddy-KE ratio: {eke_by_lat_il[pole_j] / eke_by_lat_il[eq_j]:.4f} "
      f"(fixed per-field reference: 0.025)")
""")

md(r"""
**Stable — but the hypothesis was wrong.** No pole instability reintroduced
(pole/equator eddy-KE ratio ~0.0004, if anything even better-behaved than
the per-field reference's 0.025), so raising the order to del⁸ is at least
as safe as the original del² choice. But **eddy KE is still ~0.003% of
total at day 1000 — essentially unchanged from the per-field reference's
0.0003%**, not the meaningful pickup the wavenumber analysis predicted.
Worse (or rather, more informative): its total-KE trajectory is nearly
*identical* to the per-field reference's, day for day (72.3 vs. 73.1 at
day 1000, tracking within ~1% the whole way) — both runs settle into what
looks like the same laminar, purely-zonal-mean equilibrium circulation by
day ~200 and stay there.

That's a real, useful negative result: **removing the low-order
divergence filter's collateral damping at eddy-relevant wavenumbers did
not unlock eddy growth**, which means the earlier diagnosis was
incomplete. Since T85's zonal-mean state barely changes at all between two
very differently-shaped diffusion operators, hyperdiffusion order likely
isn't the binding constraint here after all — a more likely explanation,
consistent with section 4's finding that T213 (same *low-order* per-field
filter as the original T85 reference, just finer resolution) does
eventually develop real jet-flank eddy activity after day ~650, is that
T85's horizontal resolution itself doesn't resolve whatever the
fastest-growing unstable mode is for this forcing (`dTy`, rotation rate,
static stability), independent of how it's filtered. The hyperdiffusion
order finding above is still correct and worth keeping in mind for future
filter tuning (and rules out "the timescales are too aggressive" as the
story), but it isn't, on its own, why T85 stays laminar — that looks more
like a genuine resolution question now.
""")

md(r"""
### Line profiles at 1 bar

Same three runs and same days-800-1000 averaging window as above, but as
line plots vs. latitude at a single fixed pressure (1 bar) rather than
filled sigma-pressure contours, so all three can be overlaid directly.
""")

code(r"""
def interp_to_pressure(field, sigma, ps_lat, target_p_pa):
    # field: (nsigma, nlat); sigma: (nsigma,); ps_lat: (nlat,) in Pa.
    # Per-latitude-column interpolation in sigma. np.interp flat-extrapolates
    # (clamps to the boundary value) for any column where target_p falls
    # outside the resolved sigma range, rather than extrapolating wildly.
    nlat = field.shape[1]
    out = np.full(nlat, np.nan)
    for j in range(nlat):
        target_sigma = target_p_pa / ps_lat[j]
        out[j] = np.interp(target_sigma, sigma, field[:, j])
    return out

target_p = 1.0e5  # 1 bar

d_t85_ps_lat = d_t85_ps.mean('lon').values
d_t213_ps_lat = d_t213_ps.mean('lon').values
sw_ps_lat = sw_ps_pa.mean('lon').values

sw_top_p_bar = float(sw_sigma.min() * sw_ps_lat.mean() / 1e5)
print(f"SpeedyWeather's top resolved model level sits at ~{sw_top_p_bar:.2f} bar -- "
      f"1 bar is above (i.e. at lower pressure than) that, outside its resolved domain.")
print("Its '1 bar' curves below are therefore really its top-level values (flat-extrapolated),")
print("not a genuine 1 bar sample -- a real methodological mismatch, not just a plotting detail.")

runs = ['dinosaur, T85', 'dinosaur, T213', 'SpeedyWeather.jl, T85']
lats = {'dinosaur, T85': d_t85_lat, 'dinosaur, T213': d_t213_lat, 'SpeedyWeather.jl, T85': sw_lat_vals}

u_1bar = {
    'dinosaur, T85': interp_to_pressure(d_t85_u.values, d_t85_sigma, d_t85_ps_lat, target_p),
    'dinosaur, T213': interp_to_pressure(d_t213_u.values, d_t213_sigma, d_t213_ps_lat, target_p),
    'SpeedyWeather.jl, T85': interp_to_pressure(sw_u.values, sw_sigma, sw_ps_lat, target_p),
}
temp_1bar = {
    'dinosaur, T85': interp_to_pressure(d_t85_temp.values, d_t85_sigma, d_t85_ps_lat, target_p),
    'dinosaur, T213': interp_to_pressure(d_t213_temp.values, d_t213_sigma, d_t213_ps_lat, target_p),
    'SpeedyWeather.jl, T85': interp_to_pressure(sw_temp.values, sw_sigma, sw_ps_lat, target_p),
}
teq_1bar = {
    'dinosaur, T85': lian_showman_teq(np.full_like(d_t85_lat, target_p), np.deg2rad(d_t85_lat)),
    'dinosaur, T213': lian_showman_teq(np.full_like(d_t213_lat, target_p), np.deg2rad(d_t213_lat)),
    'SpeedyWeather.jl, T85': lian_showman_teq(np.full_like(sw_lat_vals, target_p), np.deg2rad(sw_lat_vals)),
}
diff_1bar = {label: temp_1bar[label] - teq_1bar[label] for label in runs}
""")

code(r"""
colors = {'dinosaur, T85': 'tab:blue', 'dinosaur, T213': 'tab:orange', 'SpeedyWeather.jl, T85': 'tab:purple'}
styles = {'dinosaur, T85': '-', 'dinosaur, T213': '--', 'SpeedyWeather.jl, T85': ':'}

fig, axes = plt.subplots(1, 4, figsize=(20, 4.2))
panels = [
    ('zonal-mean u [m/s]', u_1bar),
    ('zonal-mean temperature [K]', temp_1bar),
    ('zonal-mean equilibrium temperature [K]', teq_1bar),
    ('zonal-mean T - Teq [K]', diff_1bar),
]

for ax, (title, data) in zip(axes, panels):
    for label in runs:
        ax.plot(lats[label], data[label], styles[label], color=colors[label], label=label, lw=2)
    ax.axhline(0, color='gray', lw=0.7, zorder=0)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('latitude [deg]')
    ax.grid(alpha=0.3)

axes[0].legend(loc='best', fontsize=8)
fig.suptitle('1 bar, days 800-1000 mean', y=1.03)
plt.tight_layout()
plt.show()
""")

md(r"""
`u` matches the eddy-KE table directly: `dinosaur` T85 and T213 are both
smooth, weak, and nearly identical to each other (no fine-scale structure
at all), while SpeedyWeather's is visibly the most vigorous and structured
of the three, including sign reversals a broad zonal average shouldn't
normally show at a single level — consistent with real jet structure, not
noise.

The **T - Teq panel's ~20K SpeedyWeather offset looks like a real
discrepancy but isn't one** — it's the top-level-vs-1-bar mismatch flagged
above, not a sign that SpeedyWeather fails to relax toward its own Teq.
Checked directly below.
""")

code(r"""
# Is SpeedyWeather's ~20K offset in the panel above real, or just the
# top-level-vs-1-bar mismatch? Check the residual at its own true top-level
# pressure (~1.56 bar) instead of forcing it to 1 bar.
sw_resid_top_level = sw_temp.values[0] - sw_teq[0]
print(f"SpeedyWeather residual at its OWN top level (sigma={sw_sigma[0]:.4f}, "
      f"~{(sw_sigma[0] * sw_ps_lat.mean() / 1e5):.2f} bar): "
      f"mean={np.nanmean(sw_resid_top_level):.2f} K, max={np.nanmax(np.abs(sw_resid_top_level)):.2f} K")
""")

md(r"""
Confirmed: at its own top level, SpeedyWeather's residual is ~0.4K mean
(max ~3K) — just as close to its equilibrium temperature as `dinosaur` is.
The large offset in the 4-panel plot above is entirely a consequence of
evaluating the *exact* 1-bar Teq analytically while sampling SpeedyWeather's
actual temperature field 0.5 bar deeper (where Teq is itself ~20K warmer)
— an artifact of forcing a single nominal pressure onto a grid that doesn't
resolve it, not evidence of a physical difference in how well either
codebase relaxes to equilibrium. **None of the three runs show a
temperature field meaningfully detached from its own local Teq** — the
real difference between them, confirmed by both the eddy-KE table and
these line plots, is in dynamical (wind/eddy) vigor, not thermal
relaxation.

### Speed comparison

`dinosaur` and SpeedyWeather.jl both ran on this machine's single A40 GPU.
Isca's spectral dycore (Fortran/MPI) has no GPU path, so its number below
is 32 CPU cores instead — a genuinely different kind of hardware, included
because it's still the most informative apples-to-apples number available
(same problem, same resolution, same machine). Timing pulled from each
run's own logs (`s/step` includes each run's one-time JIT-compile/startup
overhead, small relative to the total step count in all four cases).
""")

code(r"""
import pandas as pd

speed_table = pd.DataFrame([
    {'run': 'dinosaur, T85',              'hardware': 'A40 GPU',   'dt_s': 300, 'steps': 288_000, 'wall_s': 3_610,  },
    {'run': 'dinosaur, T213',             'hardware': 'A40 GPU',   'dt_s': 120, 'steps': 720_000, 'wall_s': 63_268, },
    {'run': 'SpeedyWeather.jl, T85',      'hardware': 'A40 GPU',   'dt_s': 288, 'steps': 300_001, 'wall_s': 49_620, },
    {'run': 'Isca, T85',                  'hardware': '32 CPU cores', 'dt_s': 300, 'steps': 5_760, 'wall_s': 1_075.8, },
])
speed_table['wall_hours'] = speed_table['wall_s'] / 3600
speed_table['s_per_step'] = speed_table['wall_s'] / speed_table['steps']
speed_table['wall_hours_per_1000days'] = speed_table['s_per_step'] * (1000 * 86400 / speed_table['dt_s']) / 3600
speed_table
""")

md(r"""
At matched output resolution (256×128) and a near-identical timestep (300s
`dinosaur` vs. 288s SpeedyWeather — *not* a case of SpeedyWeather being
crippled by an over-conservative timestep; that was an earlier, incorrect
reading of a log line that turned out not to describe the actual
integration step), **SpeedyWeather.jl costs about 13x more per step than
`dinosaur` on this hardware.** That's a genuine per-step computational
efficiency gap between JAX/XLA and Julia/CUDA.jl for this problem here, not
an artifact of the comparison setup. For context, SpeedyWeather T85's
per-step cost (~0.165s) is roughly the same order as `dinosaur`'s own
*T213* per-step cost (~0.088s), despite T213 having ~2.5x finer horizontal
resolution — `dinosaur`'s resolution-scaling cost (T85→T213, ~8x per-step,
~20x total) is itself worth keeping in mind before pushing either codebase
much further.

**Isca on 32 CPU cores (~0.187s/step) lands in almost exactly the same
per-step ballpark as SpeedyWeather.jl on the GPU (~0.165s/step)** — two
completely different hardware/language stacks (Fortran+MPI/32-core CPU vs.
Julia+CUDA.jl/GPU) converging on essentially the same wall-clock cost per
step, both roughly 13-15x slower than `dinosaur`'s JAX/XLA GPU
implementation at the same resolution. Extrapolated to a 1000-day run at
this rate, Isca would take ~15 hours — in the same range as SpeedyWeather's
actual 1000-day run (~13.8 hours) and `dinosaur`'s T213 run (~17.6 hours),
all dwarfed by `dinosaur`'s own T85 time (~1 hour).
""")

md(r"""
### Isca comparison: setup and basic sanity checks

`exp/test_cases/held_suarez/lian_showman_jupiter_t85.py` in the Isca repo
implements the same Lian-Showman forcing as a new `equilibrium_t_option`
branch in `hs_forcing.F90` (`newtonian_damping`'s teq dispatch), using a
closed-form Hermite-cubic evaluation for the log(p) taper rather than a
linear solve (Fortran has no built-in dense solver readily available here,
and the taper is a fixed, one-time 4-point Hermite interpolation, so this
avoids adding a dependency for it). Reuses `rayleigh_damping` unchanged for
velocity damping (`kf=0`, matching `dinosaur`/SpeedyWeather.jl's choice not
to apply Rayleigh drag here) — its `kv()` formula was already confirmed
identical to the other two codebases' back in section 8's config audit.
Jupiter constants (`radius`, `omega`, `grav`, `kappa`, `rdgas`) set via
`constants_nml`, matching `scales.py`/`jupiter_constants.jl` exactly;
`reference_sea_level_press`\ =\ 25 bar matches `dinosaur`/SpeedyWeather.jl's
`p0`. T85/60 levels, `dt_atmos`\ =\ 300s (same as `dinosaur`'s T85 run).

Only run for 20 days here (this was primarily the speed benchmark above,
not a converged dynamical comparison — a 1000-day run would cost Isca
~15 hours of CPU time per the extrapolation above, versus `dinosaur`'s ~1
hour, so wasn't repeated at full length). Sanity-checked directly from the
saved output rather than just a clean exit:
""")

code(r"""
isca = xr.open_dataset(
    '../../../../../isca_data/lian_showman_jupiter_t85/run0001/atmos_daily.nc',
    decode_times=False,
)
print('grid:', isca.sizes['lon'], 'x', isca.sizes['lat'], '(matches dinosaur/SpeedyWeather.jl T85 output exactly)')
print('all finite: temp =', bool(np.isfinite(isca['temp'].values).all()),
      ', ucomp =', bool(np.isfinite(isca['ucomp'].values).all()),
      ', teq =', bool(np.isfinite(isca['teq'].values).all()))

t_day20 = isca['temp'].isel(time=-1)
teq_day20 = isca['teq'].isel(time=-1)
p_top, p_bot = float(isca.pfull.isel(pfull=0)), float(isca.pfull.isel(pfull=-1))
print(f"T[top level, p={p_top:.0f} hPa]: mean={float(t_day20.isel(pfull=0).mean()):.1f} K "
      f"(Teq there: {float(teq_day20.isel(pfull=0).mean()):.1f} K, target is const_t=140K)")
print(f"T[bottom level, p={p_bot:.0f} hPa]: mean={float(t_day20.isel(pfull=-1).mean()):.1f} K "
      f"(Teq there: {float(teq_day20.isel(pfull=-1).mean()):.1f} K)")
""")

md(r"""
Grid matches, everything is finite, and the equilibrium-temperature field
itself already shows the right structure (top-level Teq sitting right at
`const_t`\ =\ 140K, bottom-level Teq in the ~400K range, matching the same
formula's boundary values checked analytically in section 8's `T -
Teq`/consistency-check work above). Actual temperature is still far from
Teq at day 20, as expected — 20 days is half of one free-atmosphere
relaxation timescale (40 days) and 5% of the deep timescale (400 days), so
this is captured mid-spin-up from its initial condition, not anywhere near
equilibrium. **This means the day-20 eddy-KE fraction here (~4.2%) is not
comparable to the day-1000 fractions quoted above for `dinosaur`/
SpeedyWeather.jl** — it reflects early transient adjustment, not an
equilibrated turbulent state, and shouldn't be read as a fourth data point
on that question. The speed comparison above is the meaningful result from
this run; a real dynamical comparison would need Isca run out to
day ~1000 like the other two.
""")

md(r"""
### Early state (day 20): all three codes at matched duration

The full 1000-day Isca run is now going (see notebook intro for status),
but while that's in progress, a fairer comparison than "Isca day 20 vs.
everyone else's day 800-1000 mean" is *everyone's* day-20 state side by
side — all three started from a similar resting/near-isothermal initial
condition, so this is really a spin-up consistency check (does the early
transient look broadly similar in sign/magnitude across codebases?) rather
than a converged-dynamics comparison. Single-snapshot, not a time mean —
noisier than the 200-day-averaged figure above, expected given how early
this is.
""")

code(r"""
# --- dinosaur T85, day 20 ---
d20 = fixed.sel(time=20)
d20_u = d20['u'].mean('lon').compute()
d20_temp = d20['temperature'].mean('lon').compute()
d20_ps_lat = d20['surface_pressure'].mean('lon').compute()
d20_p = d_t85_sigma[:, None] * d20_ps_lat.values[None, :]
d20_teq = lian_showman_teq(d20_p, np.deg2rad(d_t85_lat)[None, :])

# --- SpeedyWeather T85, day 20 ---
sw20 = sw.sel(time='2000-01-20T00:00:00')
sw20_u = sw20['u'].mean('lon').transpose('layer', 'lat').compute()
sw20_temp = sw20['temp'].mean('lon').transpose('layer', 'lat').compute() + 273.15
sw20_ps_lat = sw20['pres'].mean('lon').compute() * 100.0  # hPa -> Pa
sw20_p = sw_sigma[:, None] * sw20_ps_lat.values[None, :]
sw20_teq = lian_showman_teq(sw20_p, np.deg2rad(sw_lat_vals)[None, :])

# --- Isca T85, day 20 (its only available day so far) ---
isca_sigma = isca.pfull.values * 100.0 / 25e5  # pk=0 everywhere (pure sigma); bk gives sigma at half-levels
isca_lat = isca.lat.values
isca20_u = isca['ucomp'].isel(time=-1).mean('lon').compute()
isca20_temp = isca['temp'].isel(time=-1).mean('lon').compute()
isca20_ps_lat = isca['ps'].isel(time=-1).mean('lon').compute()
isca20_p = isca_sigma[:, None] * isca20_ps_lat.values[None, :]
isca20_teq = lian_showman_teq(isca20_p, np.deg2rad(isca_lat)[None, :])

print('shapes ok:', d20_u.shape, sw20_u.shape, isca20_u.shape)
""")

code(r"""
day20_rows = [
    ('dinosaur, T85',        d_t85_lat, d_t85_sigma, d20_u.values,    d20_temp.values,    d20_teq),
    ('SpeedyWeather.jl, T85', sw_lat_vals, sw_sigma,  sw20_u.values,   sw20_temp.values,   sw20_teq),
    ('Isca, T85',            isca_lat,  isca_sigma,   isca20_u.values, isca20_temp.values, isca20_teq),
]

u_max20 = max(np.nanmax(np.abs(r[3])) for r in day20_rows)
t_min20 = min(np.nanmin(r[4]) for r in day20_rows)
t_max20 = max(np.nanmax(r[4]) for r in day20_rows)
teq_min20 = min(np.nanmin(r[5]) for r in day20_rows)
teq_max20 = max(np.nanmax(r[5]) for r in day20_rows)
sigma_min20 = min(np.min(r[2]) for r in day20_rows)
sigma_max20 = max(np.max(r[2]) for r in day20_rows)
diff_max20 = max(np.nanmax(np.abs(r[4] - r[5])) for r in day20_rows)

fig, axes = plt.subplots(3, 4, figsize=(19, 12), sharex=True)
col_titles = [
    'zonal-mean u [m/s]', 'zonal-mean temperature [K]', 'zonal-mean equilibrium temperature [K]',
    'zonal-mean T - Teq [K]',
]

for row_idx, (label, lat, sigma, u, temp, teq) in enumerate(day20_rows):
    panels = [
        (u, 'RdBu_r', -u_max20, u_max20),
        (temp, 'inferno', t_min20, t_max20),
        (teq, 'inferno', teq_min20, teq_max20),
        (temp - teq, 'RdBu_r', -diff_max20, diff_max20),
    ]
    for col_idx, (field, cmap, vmin, vmax) in enumerate(panels):
        ax = axes[row_idx, col_idx]
        pcm = ax.pcolormesh(lat, sigma, field, cmap=cmap, vmin=vmin, vmax=vmax, shading='auto')
        ax.set_ylim(sigma_max20, sigma_min20)
        if row_idx == 0:
            ax.set_title(col_titles[col_idx])
        if col_idx == 0:
            ax.set_ylabel(f'{label}\nsigma')
        if row_idx == 2:
            ax.set_xlabel('latitude [deg]')
        fig.colorbar(pcm, ax=ax, shrink=0.85)

fig.suptitle('Day 20 snapshot (not a time mean) — all three codes, T85', y=1.01)
plt.tight_layout()
plt.show()
""")

md(r"""
Not as uneventful as expected, but not for the reason it first looked
like. `dinosaur` and Isca look strikingly similar to each other — both
nearly featureless in `u`, smooth temperature fields still well above
their target Teq. **SpeedyWeather.jl looks completely different already
by day 20**: a clear banded jet in `u` (up to ±17 m/s), and a distinct
cold anomaly pooling near the poles at depth visible in the `T - Teq`
column.

The first-pass read on this — that SpeedyWeather's less scale-selective
divergence damping (relative to `dinosaur`'s) lets it grow real structure
faster — turned out to be wrong, and worth showing the correction rather
than just fixing it silently. **Checking SpeedyWeather's actual day-0
state found the real explanation is an initial-condition mismatch, not
hyperdiffusion.** SpeedyWeather.jl's `StartFromRest` (used in
`lian_showman_long_run.jl`) combines `ConstantPressure`, `humid`, and
`JablonowskiTemperature` — the last of which is the *Earth* Jablonowski &
Williamson (2006) baroclinic-wave-test temperature profile
(`u₀=35 m/s` implied background jet, `Tmin=200K` clamp), never overridden
for Jupiter. Checked directly against the actual day-0 output:
zonal-mean temperature there ranges 77-244K, with the **top layer warmer
than the bottom** (201K vs. 170K) — the opposite vertical sense from
Lian-Showman's physically correct profile (deep atmosphere should be the
*hot* end, ~400K, not the cold one). Wind starts at exactly zero. So
SpeedyWeather spends its first days/weeks in a large geostrophic/thermal-
wind adjustment away from a badly Earth-shaped, upside-down-in-depth
temperature field — not demonstrating faster baroclinic-instability growth
from a small seed at all. `dinosaur`'s IC, by contrast, actually *does*
carry an explicit random perturbation (~0.2% surface-pressure noise via
`jax.random.PRNGKey`, `isothermal_rest_atmosphere`) on top of a genuinely
isothermal, Jupiter-appropriate background — a much smaller, physically
sane starting point, which is why its day-20 state stays quiet.

**This doesn't retroactively undermine the day-1000 comparisons above**
— 1000 days is ~25 free-atmosphere relaxation timescales (40 days each),
so the thermal field has had ample opportunity to forget this initial
condition by then, and the day-1000 eddy-KE-fraction gap (~0.0003% vs.
~19%) was diagnosed independently of anything happening at day 20. But it
*is* a genuine, previously-unnoticed bug in the SpeedyWeather.jl Jupiter
port worth fixing (initialize from an isothermal or Teq-consistent state
instead), and it tempers how much weight the "still gently rising KE at
day 1000, not fully converged" observation from section 7 should carry —
some of that could plausibly be slow residual adjustment from this bad
start rather than pure physical spin-up, given the very long 400-day deep
timescale. Isca's day-20 state resembling `dinosaur`'s rather than
SpeedyWeather's is consistent with Isca also starting from a sane
(Held-Suarez-style rest) initial condition, not a hyperdiffusion
difference — not surprising in hindsight, given this correction.
""")

md(r"""
### Isca, T85: the full 1000-day run

The full run (`lian_showman_jupiter_t85_1000day.py`, 20 restart segments
of 50 days each) has completed — ~14.1 hours wall clock on 32 cores, close
to the ~14.9 hour extrapolation from the 20-day speed benchmark. Loading
all 20 segments together for the same day-800-1000-mean comparison used
for `dinosaur`/SpeedyWeather.jl above.
""")

code(r"""
isca_files = sorted(glob.glob('../../../../../isca_data/lian_showman_jupiter_t85_1000day/run*/atmos_10day.nc'))
isca_1000 = xr.concat([xr.open_dataset(f, decode_times=False) for f in isca_files], dim='time').sortby('time')
isca_1000 = isca_1000.assign_coords(time=('time', isca_1000.time.values - float(isca_1000.time.min()) + 10))

print('all finite: temp =', bool(np.isfinite(isca_1000['temp'].values).all()),
      ', ucomp =', bool(np.isfinite(isca_1000['ucomp'].values).all()))
print('n snapshots:', isca_1000.sizes['time'], ' days:', float(isca_1000.time.min()), '-', float(isca_1000.time.max()))

isca_ke_proxy = (0.5 * (isca_1000['ucomp']**2 + isca_1000['vcomp']**2)).mean(['lon', 'lat', 'pfull']).compute()
for d in [10, 100, 200, 500, 800, 1000]:
    idx = int(np.argmin(np.abs(isca_1000.time.values - d)))
    print(f"day~{d}: domain-mean KE proxy = {float(isca_ke_proxy.isel(time=idx)):.4f}")
""")

md(r"""
Finite throughout, and the same qualitative shape as `dinosaur`'s and
SpeedyWeather.jl's own KE trajectories — a rapid rise over the first
~100-200 days, then a near-plateau out to day 1000. Numbers aren't
directly comparable across codes (different KE normalizations/diagnostics)
but the *shape* is consistent with a genuinely converged run, not a still-
transient one.
""")

code(r"""
# NOTE: Isca's saved fields here are 10-day *time means* (cell_methods='time: mean',
# average_DT=10 days in the file) -- unlike dinosaur's and SpeedyWeather.jl's instantaneous
# snapshots. A 10-day running mean will substantially cancel any traveling/transient eddy
# signal with a period shorter than ~10 days, so this number is *not* directly comparable
# to the snapshot-based eddy-KE fractions above -- flagged explicitly, not glossed over.
isca_u_last = isca_1000['ucomp'].isel(time=-1)
isca_v_last = isca_1000['vcomp'].isel(time=-1)
isca_u_bar, isca_v_bar = isca_u_last.mean('lon'), isca_v_last.mean('lon')
isca_zke = float((0.5 * (isca_u_bar**2 + isca_v_bar**2)).sum().compute())
isca_eke = float((0.5 * ((isca_u_last - isca_u_bar)**2 + (isca_v_last - isca_v_bar)**2)).mean('lon').sum().compute())
print(f"Isca, T85 (10-day-mean fields, day 1000): zonal-mean KE={isca_zke:.2f}, "
      f"eddy KE={isca_eke:.4f}, eddy fraction={isca_eke / (isca_zke + isca_eke):.6f}")
""")

md(r"""
**Caveat resolved directly**, rather than left open: continued the run 30
more days from its final (day 1000) restart, this time with instantaneous
daily snapshots (`time_avg=False`, confirmed via `cell_methods='time:
point'` in the saved file) instead of 10-day means, specifically to check
whether the near-zero eddy-KE result above was a averaging artifact.
""")

code(r"""
isca_snap = xr.open_dataset(
    '../../../../../isca_data/lian_showman_jupiter_t85_1000day_snapshot30/run0001/atmos_daily_snapshot.nc',
    decode_times=False,
)
print('all finite:', bool(np.isfinite(isca_snap['temp'].values).all()))

for ti in [0, 9, 19, 29]:
    u = isca_snap['ucomp'].isel(time=ti)
    v = isca_snap['vcomp'].isel(time=ti)
    u_bar, v_bar = u.mean('lon'), v.mean('lon')
    zke = float((0.5 * (u_bar**2 + v_bar**2)).sum())
    eke = float((0.5 * ((u - u_bar)**2 + (v - v_bar)**2)).mean('lon').sum())
    print(f"day {1001 + ti}: zonal-mean KE={zke:.2f}, eddy KE={eke:.4f}, "
          f"eddy fraction={eke / (zke + eke):.6f}")
""")

md(r"""
**It wasn't an artifact.** True instantaneous snapshots give an eddy-KE
fraction of ~0.02-0.03% — about 5-10x higher than the 10-day-mean estimate
(consistent with some transient signal being smoothed out by the running
mean, as suspected), but still two to three orders of magnitude below
SpeedyWeather.jl's ~19%, and squarely in the same "near-zero" regime as
both `dinosaur` configurations. This closes the gap flagged earlier —
Isca's near-zero eddy activity at T85 is real, not a diagnostic artifact,
strengthening the section 9 finding that resolution (not codebase-specific
behavior) is the more likely explanation for T85 staying laminar across
every one of these properly-initialized setups.
""")

code(r"""
# --- extend the day-800-1000 zonal-mean comparison with Isca T85 ---
window = isca_1000.time.values >= (isca_1000.time.values.max() - 200)
sub = isca_1000.isel(time=window)
isca_sigma_1000 = isca_1000.pfull.values * 100.0 / 25e5
isca_lat_1000 = isca_1000.lat.values
isca_u_1000 = sub['ucomp'].mean(['lon', 'time']).compute()
isca_temp_1000 = sub['temp'].mean(['lon', 'time']).compute()
isca_ps_1000 = sub['ps'].mean('time').compute()
isca_p_1000 = isca_sigma_1000[:, None] * isca_ps_1000.mean('lon').values[None, :]
isca_teq_1000 = lian_showman_teq(isca_p_1000, np.deg2rad(isca_lat_1000)[None, :])

rows4 = rows + [('Isca, T85', isca_lat_1000, isca_sigma_1000, isca_u_1000.values, isca_temp_1000.values, isca_teq_1000)]

u_max4 = max(np.nanmax(np.abs(r[3])) for r in rows4)
t_min4 = min(np.nanmin(r[4]) for r in rows4)
t_max4 = max(np.nanmax(r[4]) for r in rows4)
teq_min4 = min(np.nanmin(r[5]) for r in rows4)
teq_max4 = max(np.nanmax(r[5]) for r in rows4)
sigma_min4 = min(np.min(r[2]) for r in rows4)
sigma_max4 = max(np.max(r[2]) for r in rows4)
diff_max4 = max(np.nanmax(np.abs(r[4] - r[5])) for r in rows4)

fig, axes = plt.subplots(4, 4, figsize=(19, 16), sharex=True)
for row_idx, (label, lat, sigma, u, temp, teq) in enumerate(rows4):
    panels = [
        (u, 'RdBu_r', -u_max4, u_max4),
        (temp, 'inferno', t_min4, t_max4),
        (teq, 'inferno', teq_min4, teq_max4),
        (temp - teq, 'RdBu_r', -diff_max4, diff_max4),
    ]
    for col_idx, (field, cmap, vmin, vmax) in enumerate(panels):
        ax = axes[row_idx, col_idx]
        pcm = ax.pcolormesh(lat, sigma, field, cmap=cmap, vmin=vmin, vmax=vmax, shading='auto')
        ax.set_ylim(sigma_max4, sigma_min4)
        if row_idx == 0:
            ax.set_title(col_titles[col_idx])
        if col_idx == 0:
            ax.set_ylabel(f'{label}\nsigma')
        if row_idx == 3:
            ax.set_xlabel('latitude [deg]')
        fig.colorbar(pcm, ax=ax, shrink=0.85)

fig.suptitle('Adding Isca, T85 (days 800-1000 mean) to the comparison', y=1.005)
plt.tight_layout()
plt.show()
""")

code(r"""
speed_table.loc[len(speed_table)] = {
    'run': 'Isca, T85 (full 1000 days)', 'hardware': '32 CPU cores',
    'dt_s': 300, 'steps': 288_000, 'wall_s': 50_783,
    'wall_hours': 50_783 / 3600, 's_per_step': 50_783 / 288_000,
    'wall_hours_per_1000days': 50_783 / 3600,
}
speed_table
""")

md(r"""
**Zonal-mean structure: Isca looks like `dinosaur`, not SpeedyWeather.jl.**
Weak, smooth zonal-mean `u` with no jet structure, temperature sitting
close to Teq everywhere — the same qualitative picture as both `dinosaur`
rows, not SpeedyWeather's banded jets and structured T-Teq residual.
Consistent with the day-20 comparison above and with the (caveated) eddy
KE fraction: essentially zero, matching `dinosaur`'s ~0.0003%/~0.003%
rather than SpeedyWeather's ~19%.

**This reframes the whole investigation.** The original question was "why
does `dinosaur` suppress eddies that SpeedyWeather.jl develops" — treating
SpeedyWeather's ~19% eddy KE as the expected/correct behavior and
`dinosaur` as the anomaly. **Three independently-implemented
configurations now agree on near-zero eddy KE at T85 for this exact
forcing** (`dinosaur`'s original per-field filter, `dinosaur`'s del⁸
Isca-like filter, and Isca's own spectral core) — and the *one* codebase
that disagrees, SpeedyWeather.jl, is the one just found to be integrating
from a badly wrong, Earth-shaped initial condition. That doesn't prove
SpeedyWeather's eddy activity is purely an initial-condition artifact —
its eddy-KE number is from day 1000, ~25 free-atmosphere relaxation
timescales past initialization, plenty of time to forget a bad start
thermally — but the balance of evidence has shifted: **it's now at least
as plausible that SpeedyWeather is the outlier because of its IC bug as it
is that `dinosaur`/Isca are both somehow suppressing real physics.** The
hyperdiffusion-order investigation earlier in this section, while a
real and correct finding about relative filter scale-selectivity, turned
out not to be the answer either (the del⁸ retest didn't produce eddies).

**The decisive next step is a clean SpeedyWeather.jl re-run** from a
genuinely isothermal/Jupiter-consistent initial condition (matching
`dinosaur`'s `isothermal_rest_atmosphere` approach), not yet done. If its
eddy KE fraction collapses toward `dinosaur`/Isca's near-zero level from a
sane start, that settles this cleanly: T85 just doesn't support this
instability for this forcing, on any of the three codebases, and the
original "polar instability" investigation this notebook started from was
actually chasing an artifact-driven outlier rather than something
`dinosaur`-specific. If SpeedyWeather's eddy activity persists even from a
clean start, that would instead point back at some other genuine
structural difference (time-stepping scheme, grid type) worth pinning
down. Either way, this is a more informative and better-defined question
than where section 8 started.
""")

# ---------------------------------------------------------------------------
md(r"""
## 9. Checking against Lian & Showman (2008) directly

Re-read the source paper (`papers/2008-Deep_jets_on_gas-giant_planets.pdf`
in the `google_dinosaur` repo) closely, focusing on numerical details, to
check our `LianShowmanForcing` port against it and to compare our results
directly against the paper's own Figure 3.

### Numerical details in the paper

- **Model**: MITgcm, hydrostatic primitive equations in *pressure*
  coordinates (we use sigma — a different vertical coordinate, but the
  physics/forcing translate directly).
- **Resolution**: their production Jupiter-parameter runs use
  **512×256 (0.703125°), 22-30 vertical layers**, log-spaced from 0.033 bar
  to the basal pressure. **They explicitly tried 256×128 — our exact T85
  output resolution — and rejected it**: "simulations with Jupiter
  parameters and a lower horizontal resolution of 256×128 exhibited much
  weaker eddy activity because they inadequately resolved the deformation
  radius; such a low resolution is therefore insufficient for resolving
  baroclinic instabilities on Jupiter, and these simulations are not shown
  here." This is a direct, independent, paper-stated confirmation of
  section 8's resolution hypothesis — not just consistent with it, the
  paper's own authors hit and abandoned the exact same resolution for the
  exact same reason.
- **Physical constants**: `a=71492 km`, `Ω=1.7585e-4 /s`,
  `cp=13000 J/K/kg`, `κ=0.29`, `g=22.88 m/s²` — exactly matching
  `scales.py`/`jupiter_constants.jl`/`constants_nml` across all three of
  our codebases. No discrepancy here.
- **Relaxation timescales**: 40 days (shallow, matches our `ka`) and
  400 days (weak deep damping "to help maintain numerical stability",
  matches our `ks`). No discrepancy.
- **Filtering**: "no explicit viscosity, but a fourth-order Shapiro filter
  (analogous to eighth-order hyperviscosity) and zonal polar filter" — much
  closer to SpeedyWeather's/Isca's higher-order approach (section 9 [sic,
  section 8]'s hyperdiffusion comparison) than `dinosaur`'s original
  del²-divergence-heavy per-field filter.
- **Initial condition**: "no winds... temperature structure equal to
  θref with the addition of a weak (~10⁻⁴ K) thermal perturbation to break
  the longitudinal symmetry" — an isothermal-rest start with a tiny
  explicit seed, matching `dinosaur`'s `isothermal_rest_atmosphere`
  approach (and the just-launched clean SpeedyWeather.jl re-run), not the
  Earth-Jablonowski state the original SpeedyWeather.jl run used.

### Two real discrepancies found in `LianShowmanForcing`

1. **Only mode A was ever implemented.** The paper tests three forcing
   patterns (`δθ(φ,p)`, Eq. (6)/Fig. 2): mode A (`θ·cos²(lat)`, smooth,
   hot equator/cold poles — what every run this session has used, with
   `θ=8K` matching the paper's mode-A/C amplitude exactly), mode B
   (`θ·cos²(8·lat)` for `|lat|<78.75°`, else 0 — alternating hot/cold
   bands, `θ=2.6K`), and mode C (`θ·(1-cos²(lat))`, opposite sign to A).
   **Mode B is the case that produces Jupiter's equatorial superrotation
   and violates the barotropic/Charney-Stern stability criteria** — mode A
   does neither. Added `mode='A'|'B'|'C'` to `LianShowmanForcing`.
2. **`δθ` was never confined to the forced layer.** The paper is explicit
   that the perturbation amplitude "θ is constant... at `p≤pT` and zero at
   `p>pT`" — i.e. the deep atmosphere's *target* temperature has no
   latitudinal structure at all; only the shallow layer's does. Our port
   had been adding `dTy·cos²(lat)` at *every* pressure level unconditionally
   — meaning every run so far, including the T85/T213 reference cases, has
   been forcing the whole column's target temperature with a lateral
   gradient, not genuinely "shallow forcing" as the paper defines and
   depends on for its deep-jets-from-shallow-forcing result. Added
   `p_forcing_top` (used at 10 bar, the paper's own dashed-line pressure in
   Fig. 3, for the new mode-B run below) to confine it properly; left as
   `None`/unconfined by default so the already-completed mode-A runs are
   unaffected and remain reproducible.

One further, unresolved discrepancy worth flagging: Fig. 3's dashed line
(pT=10 bar) sits well above the bottom of their domain, with "ten times as
much mass" below it as above — implying a bottom pressure around ~100 bar
for their primary Jupiter runs, not the 25 bar `dinosaur`/SpeedyWeather.jl/
Isca have used throughout this session (25 bar was chosen as the *low* end
of the paper's own stated 25-1000 bar exploration range, not their actual
main-case value). Not corrected here — would need a new run to check its
effect — but worth keeping in mind.
""")

md(r"""
### Direct comparison to Figure 3

Figure 3 shows mode-A zonal-mean zonal wind at 24, 278, 347, and 1157 Earth
days. Reproducing the same style (log-pressure y-axis in bar, matched
diverging color scale, dashed line at their pT=10 bar) using our own
mode-A T85 and T213 reference runs, at the closest available saved times
(10-day cadence, so day 20/280/350/1000 rather than 24/278/347/1157):
""")

code(r"""
target_days = [24, 278, 347, 1000]  # paper: 24, 278, 347, 1157 (1157 unavailable past our 1000-day runs)
labels = ['24d (paper) / ~20d (ours)', '278d', '347d/350d', '1157d (paper) / 1000d (ours)']

fig, axes = plt.subplots(2, 4, figsize=(20, 9), sharey=True)

for row_idx, (ds, name) in enumerate([(fixed, 'dinosaur T85'), (t213_fixed, 'dinosaur T213')]):
    sigma = ds.level.values
    lat_ = ds.lat.values
    ps_mean = float(ds['surface_pressure'].mean())  # Pa, ~25 bar
    p_bar = sigma * ps_mean / 1e5  # bar

    for col_idx, td in enumerate(target_days):
        idx = int(np.argmin(np.abs(ds.time.values - td)))
        actual_day = int(ds.time.values[idx])
        u = ds['u'].isel(time=idx).mean('lon').compute().values  # (level, lat)
        ax = axes[row_idx, col_idx]
        vmax = max(np.abs(np.nanmin(u)), np.abs(np.nanmax(u)), 1.0)
        pcm = ax.pcolormesh(lat_, p_bar, u, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
        ax.set_yscale('log')
        ax.axhline(10, color='k', linestyle='--', lw=1)  # paper's pT for the main Jupiter runs
        if row_idx == 0:
            ax.set_title(f'{labels[col_idx]}\n(actual day {actual_day})')
        if col_idx == 0:
            ax.set_ylabel(f'{name}\npressure [bar]')
        if row_idx == 1:
            ax.set_xlabel('latitude [deg]')
        fig.colorbar(pcm, ax=ax, shrink=0.85, label='u [m/s]')

# sharey=True links all axes' y-limits -- invert once, not once per axis
# (calling invert_yaxis() in the loop above toggled it back and forth,
# netting to *not* inverted since 8 axes is an even number of toggles).
axes[0, 0].invert_yaxis()
plt.tight_layout()
plt.show()
""")

md(r"""
**A dramatic, unambiguous divergence.** In the paper's Fig. 3, the flow
starts wide and smooth (panel a, day 24) but *breaks up* into numerous
narrow mid-latitude jets by day 278-347 (panels b-c), then develops deep
structure by day 1157 (panel d) — the whole point of the figure. **Our
simulations never do this.** At every single time checked, from day 20 to
day 1000, both T85 and T213 show essentially the *same* smooth, single
two-lobed pattern the paper shows only fleetingly at day 24, just growing
slowly in magnitude — not breaking up into multiple jets at any point.
T213 shows a faint hint of extra structure right at the equator by day
1000 (consistent with section 4's finding of late jet-flank eddies there),
but nothing remotely like the paper's rapid multi-jet transition.

This lines up with everything else in this section: our simulations are
stuck in the pre-breakup transient regime the paper describes at its
*earliest* snapshot, and the paper's own text explains why — 256×128 (T85)
is a resolution they explicitly found insufficient to resolve the
deformation radius and support baroclinic instability at real Jupiter
parameters. T213 is finer but still likely well short of their production
512×256, which is consistent with T213 only showing the faintest hint of
the transition rather than the real thing. The `p_forcing_top`/deep-mass
discrepancies above are plausible *additional* contributors but the
resolution gap, independently confirmed by the paper's own text, looks
like the primary explanation.
""")

md(r"""
### Mode B: implementation and a new run

`mode='B'` and `p_forcing_top=10 bar` (matching the paper's Fig. 3 dashed
line) were added to `LianShowmanForcing` and verified directly against the
analytic formula before launching anything: the banded `cos²(8·lat)`
pattern oscillates correctly between the background value and
`+dTy` within `|lat|<78.75°`, and the deep layer (`p>p_forcing_top`) is
exactly latitude-independent (zero perturbation), confirming the
confinement works as intended.

`run_lian_showman_modeB_t85_1000day.py` (same grid/timestep/filter as the
working mode-A T85 reference case, so the forcing pattern is the only
intentional difference) has completed. Given the resolution finding above,
low expectations were warranted going in — if 256×128 can't resolve
mode-A's baroclinic instability, there was no obvious reason mode B's
finer-scale forcing pattern would fare better. **It did, dramatically.**
""")

code(r"""
modeB_t85 = load_run('lian_showman_modeB_t85_1000day')
ke_modeB = modeB_t85['total_kinetic_energy'].values
print('all finite:', bool(np.isfinite(ke_modeB).all()))
for d in [10, 100, 300, 500, 700, 1000]:
    idx = int(np.argmin(np.abs(modeB_t85.time.values - d)))
    print(f"day {int(modeB_t85.time.values[idx]):4d}: total_kinetic_energy={ke_modeB[idx]:10.2f}")
""")

md(r"""
Finite throughout, and the total kinetic energy is roughly **15x larger by
day 1000 than the mode-A T85 reference case's** (~1135 vs. ~73 in the same
units at day 910) — a qualitatively different, far more energetic flow
regime, not just a quantitative tweak.
""")

code(r"""
target_days = [12, 104, 400, 1000]  # paper's Fig. 4: 12, 104, 926, 6481 days
sigma_modeB = modeB_t85.level.values
lat_modeB = modeB_t85.lat.values
ps_modeB = float(modeB_t85['surface_pressure'].mean())
p_bar_modeB = sigma_modeB * ps_modeB / 1e5

fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
for col_idx, td in enumerate(target_days):
    idx = int(np.argmin(np.abs(modeB_t85.time.values - td)))
    actual_day = int(modeB_t85.time.values[idx])
    u = modeB_t85['u'].isel(time=idx).mean('lon').compute().values
    ax = axes[col_idx]
    vmax = max(np.abs(np.nanmin(u)), np.abs(np.nanmax(u)), 1.0)
    pcm = ax.pcolormesh(lat_modeB, p_bar_modeB, u, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
    ax.set_yscale('log')
    ax.axhline(10, color='k', linestyle='--', lw=1)
    ax.set_title(f'day {actual_day}')
    ax.set_xlabel('latitude [deg]')
    fig.colorbar(pcm, ax=ax, shrink=0.85, label='u [m/s]')
axes[0].set_ylabel('pressure [bar]')
axes[0].invert_yaxis()  # sharey=True: invert once, not once per axis
fig.suptitle('dinosaur, T85, mode B: zonal-mean u evolution', y=1.03)
plt.tight_layout()
plt.show()
""")

md(r"""
**Unlike every mode-A run this session, mode B breaks up into multiple
alternating zonal jets, and a strong equatorial superrotation develops and
dominates by day 400-1000** — the two headline features of the paper's own
mode-B result (Figs. 4 and 5), both reproduced here, at the exact
resolution the paper found insufficient for mode A. This isn't a subtle
effect: compare directly to the mode-A comparison figure above, where T85
and T213 both stayed locked in a single smooth two-lobed pattern for the
entire 1000 days.
""")

code(r"""
u_bar_modeB_last = modeB_t85['u'].isel(time=-1).mean('lon').compute()
eq_j = int(np.argmin(np.abs(lat_modeB)))
p_target_idx = int(np.argmin(np.abs(p_bar_modeB - 0.5)))
print(f"equatorial zonal-mean u at day 1000, p~{p_bar_modeB[p_target_idx]:.2f} bar: "
      f"{float(u_bar_modeB_last[p_target_idx, eq_j]):.1f} m/s")
print(f"(paper's mode-B equatorial jet reaches ~80-120 m/s by day 2310-3000, "
      f"at a pressure of ~0.5 bar)")

# eddy KE fraction over time -- checking for the paper's "spike then decline" pattern
print()
for d in [10, 50, 100, 150, 200, 300, 400, 600, 800, 1000]:
    idx = int(np.argmin(np.abs(modeB_t85.time.values - d)))
    u = modeB_t85['u'].isel(time=idx)
    v = modeB_t85['v'].isel(time=idx)
    u_bar, v_bar = u.mean('lon'), v.mean('lon')
    zke = float((0.5 * (u_bar**2 + v_bar**2)).sum().compute())
    eke = float((0.5 * ((u - u_bar)**2 + (v - v_bar)**2)).mean('lon').sum().compute())
    print(f"day {int(modeB_t85.time.values[idx]):4d}: zonal-mean KE={zke:10.2f}  "
          f"eddy KE={eke:10.4f}  eddy fraction={eke / (zke + eke):.6f}")
""")

md(r"""
The equatorial jet reaches **~99 m/s eastward by day 1000**, right in the
paper's own reported range for mode B (~80-120 m/s, albeit at their later
times of 2310-3000 days — ours got there faster). The eddy-KE *fraction*
is small at every point checked (peaking under 3% even during the
early transient) because the zonal-mean KE itself grows so large so
quickly that it dominates the denominator — this doesn't mean eddies
weren't doing real work. The paper's own Fig. 12 describes exactly this
pattern: eddy activity spikes early, does the work of building the jets
via baroclinic instability, then subsides once the flow reaches a
quasi-steady equilibrium with strong zonal-mean jets and comparatively
weak residual eddies — consistent with what's seen here (eddy KE dips to
a minimum around day 150-200, then rises again as the jets keep
developing, never dominating the now-much-larger zonal-mean KE).

One structural difference from the paper worth noting: at day 1000 the
equatorial jet here is a single smooth peak centered exactly on the
equator, not the paper's "horned" double-peak structure (maxima at ~±7°,
local minimum at the equator) that they report at their earlier times
before it smooths into a single peak at depth by ~day 2000-3000. Possibly
our run has simply evolved further into that same sequence already by
day 1000, possibly it's a genuine difference — a longer run or an earlier
snapshot would help settle it, not done here.

**Important caveat on causality**: this run changed *two* things at once
relative to the mode-A reference (the mode-B banded forcing pattern *and*
the `p_forcing_top` shallow-forcing confinement fix, both new this
session). Both are true to the paper, so this is a legitimate "does a
faithful mode-B reproduction work" test — but it doesn't by itself
isolate which of the two changes is responsible for T85 suddenly
supporting rich eddy activity where mode A never did. A mode-A run *with*
the `p_forcing_top` confinement added (isolating just that fix) would be
needed to separate the two effects; not done here, but a natural
follow-up given how large the effect turned out to be.

A T213 mode-B run (`run_lian_showman_modeB_t213_1000day.py`) is in
progress to check whether finer resolution changes this picture further,
matching how T213 was tried after T85's mode-A success earlier in this
investigation.
""")

# ---------------------------------------------------------------------------
md(r"""
## 10. Eddy-flux diagnostics (`lian_showman_diagnostics.py`)

Before setting up any paper-matching-resolution runs, built and tested a
reusable diagnostics module implementing the paper's own formalism
(Section 2.2, Eq. (7)/(8)): traveling + stationary eddy momentum/heat flux
(following Karoly et al. 1998's decomposition, which the paper cites),
the resulting eddy-induced acceleration, Coriolis acceleration on the
mean-meridional wind, the `a_eddy` forcing metric (Eq. 8), the
mean-meridional overturning streamfunction (Fig. 9), and the Rhines
scale (Fig. 14). Deliberately decoupled from any one model's variable/
dimension-naming conventions (plain `xarray.DataArray`s in, dimension
names passed as arguments) so the same functions apply to `dinosaur`,
Isca, or SpeedyWeather.jl output alike.

9 unit tests (`lian_showman_diagnostics_test.py`) check each function
against hand-constructed synthetic fields with a known analytic answer
(e.g. a pure traveling wave should show up as traveling flux only, a
pure standing pattern as stationary flux only, a uniform `v` should
integrate to a linear streamfunction, etc.) — caught one real bug this
way (the `a_eddy` forced-layer mask was checking each layer's *top*
interface pressure against `p_forcing_top` rather than its midpoint,
which let the bottom layer count as "in the forced layer" even when it
extended far below it).
""")

code(r"""
import lian_showman_diagnostics as lsd

RADIUS_JUP = 71492e3

def eddy_diag_summary(ds, label, window_days=200):
    window = ds.time.values >= (ds.time.values.max() - window_days)
    sub = ds.isel(time=window)
    u = sub['u'].compute()
    v = sub['v'].compute()
    mom_flux = lsd.eddy_flux(u, v)
    accel = lsd.meridional_divergence(mom_flux['total'], radius=RADIUS_JUP)
    print(f"{label}: max |eddy accel| = {float(np.abs(accel).max()):.3e} m/s^2, "
          f"momentum flux range = [{float(mom_flux['total'].min()):.3e}, "
          f"{float(mom_flux['total'].max()):.3e}] m^2/s^2")

eddy_diag_summary(fixed, 'mode A, T85')
eddy_diag_summary(modeB_t85, 'mode B, T85')
""")

md(r"""
This alone cleanly discriminates the two regimes already established
above: mode A's eddy acceleration is ~5e-10 m/s² (indistinguishable from
numerical noise), while mode B's is ~1.6e-6 m/s² — over 3000x larger, and
qualitatively closer to (if still ~6x smaller than) the paper's own
reported "~10⁻⁵ m/s²" for actively-eddying cases. The momentum flux range
is ~2000x larger for mode B too. Both consistent with everything found
in section 9.
""")

code(r"""
window = modeB_t85.time.values >= (modeB_t85.time.values.max() - 200)
sub = modeB_t85.isel(time=window)
u_mb, v_mb = sub['u'].compute(), sub['v'].compute()
mom_flux_mb = lsd.eddy_flux(u_mb, v_mb)
accel_mb = lsd.meridional_divergence(mom_flux_mb['total'], radius=RADIUS_JUP)
v_bar_bar_mb = v_mb.mean(['lon', 'time'])
coriolis_mb = lsd.coriolis_acceleration(v_bar_bar_mb, omega=1.7585e-4)
u_bar_bar_mb = u_mb.mean(['lon', 'time'])

sigma_mb = modeB_t85.level.values
ps_mb = float(modeB_t85['surface_pressure'].mean())
p_bar_mb = sigma_mb * ps_mb / 1e5
lat_mb = modeB_t85.lat.values
level_idx = int(np.argmin(np.abs(p_bar_mb - 0.37)))  # matching the paper's Fig. 8 level

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(lat_mb, u_bar_bar_mb.isel(level=level_idx).values)
axes[0].set_xlabel('latitude [deg]'); axes[0].set_ylabel('u [m/s]')
axes[0].set_title(f'mode B, T85: zonal-mean u at {p_bar_mb[level_idx]:.2f} bar')
axes[0].axhline(0, color='gray', lw=0.5)

axes[1].plot(lat_mb, accel_mb.isel(level=level_idx).values, label="eddy accel -d/dy([u'v']+[u*v*])")
axes[1].plot(lat_mb, coriolis_mb.isel(level=level_idx).values, '--', label='Coriolis accel f[v]')
axes[1].set_xlabel('latitude [deg]'); axes[1].set_ylabel('acceleration [m/s^2]')
axes[1].set_title('eddy vs. Coriolis acceleration (cf. Fig. 8)')
axes[1].axhline(0, color='gray', lw=0.5)
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
""")

md(r"""
**One thing this surfaced that isn't fully resolved yet**: the paper
reports a strong *anticorrelation* between eddy acceleration and Coriolis
acceleration at most latitudes (their Fig. 8) — "they sum to nearly zero
away from the equator." At this level/window (0.37 bar, days 800-1000),
the correlation here comes out only weakly positive (~0.1-0.3, checked
both with and without the polar-most grid points, which show a clear
numerical edge artifact in the latitude-derivative — excluded from that
number). Two live possibilities, not yet distinguished: (1) by day
800-1000 this run has already settled into a more relaxed quasi-steady
state than the paper's comparison snapshots (mostly day 926, i.e. much
earlier in a run that continues to day 6481), so the tight force balance
may simply not be as sharp this late; or (2) something in the exact
window/level choice matters more than expected. Worth checking an earlier
window (e.g. days 100-300, where section 9's eddy-KE trajectory shows more
activity) before reading too much into this — not done yet, flagged
honestly rather than glossed over.
""")

md(r"""
The streamfunction (matching Fig. 9's diagnostic) is also implemented and
usable via `lsd.meridional_streamfunction` — not run here, but ready for
the next round of analysis alongside the momentum-flux tools above.
""")

# ---------------------------------------------------------------------------
md(r"""
## 11. T170 (paper resolution): dinosaur mode A

Following up on section 9's finding that `dinosaur`'s T213 (640×320) is
already *finer* than the paper's own grid yet still doesn't reproduce
their mode-A multi-jet result, and Stephen's explicit request (on leaving
for a week — see `WEEK_PLAN_2026-08-28.md`) to re-run at the paper's exact
resolution: T170 (512×256, `gaussian_nodes=128`) — with the newly-added
`p_forcing_top=10 bar` confinement applied to mode A for the first time
(previously only mode B had it), so this is also a cleaner test than the
T85/T213 mode-A runs in section 9, which predate that fix.
""")

code(r"""
t170_modeA = load_run('lian_showman_modeA_t170_1000day')
print('grid:', t170_modeA.sizes['lon'], 'x', t170_modeA.sizes['lat'])
ke_t170a = t170_modeA['total_kinetic_energy'].values
print('all finite:', bool(np.isfinite(ke_t170a).all()))
for d in [50, 100, 300, 500, 700, 1000]:
    idx = int(np.argmin(np.abs(t170_modeA.time.values - d)))
    print(f"day {int(t170_modeA.time.values[idx]):4d}: total_kinetic_energy={ke_t170a[idx]:.3f}")
""")

code(r"""
target_days = [50, 300, 350, 1000]  # closest available to the paper's 24/278/347/1157
sigma_t170a = t170_modeA.level.values
lat_t170a = t170_modeA.lat.values
ps_t170a = float(t170_modeA['surface_pressure'].mean())
p_bar_t170a = sigma_t170a * ps_t170a / 1e5

fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
for col_idx, td in enumerate(target_days):
    idx = int(np.argmin(np.abs(t170_modeA.time.values - td)))
    actual_day = int(t170_modeA.time.values[idx])
    u = t170_modeA['u'].isel(time=idx).mean('lon').compute().values
    ax = axes[col_idx]
    vmax = max(np.abs(np.nanmin(u)), np.abs(np.nanmax(u)), 1.0)
    pcm = ax.pcolormesh(lat_t170a, p_bar_t170a, u, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
    ax.set_yscale('log')
    ax.axhline(10, color='k', linestyle='--', lw=1)
    ax.set_title(f'day {actual_day}')
    ax.set_xlabel('latitude [deg]')
    fig.colorbar(pcm, ax=ax, shrink=0.85, label='u [m/s]')
axes[0].set_ylabel('pressure [bar]')
axes[0].invert_yaxis()  # sharey=True: invert once, not once per axis
fig.suptitle('dinosaur, T170, mode A: zonal-mean u evolution (cf. paper Fig. 3)', y=1.03)
plt.tight_layout()
plt.show()
""")

code(r"""
window = t170_modeA.time.values >= (t170_modeA.time.values.max() - 200)
sub = t170_modeA.isel(time=window)
u_t170a, v_t170a = sub['u'].compute(), sub['v'].compute()
mom_flux_t170a = lsd.eddy_flux(u_t170a, v_t170a)
accel_t170a = lsd.meridional_divergence(mom_flux_t170a['total'], radius=RADIUS_JUP)
print(f"max |eddy accel| (T170, mode A) = {float(np.abs(accel_t170a).max()):.3e} m/s^2")

u_last_t170a = t170_modeA['u'].isel(time=-1)
v_last_t170a = t170_modeA['v'].isel(time=-1)
u_bar_t170a, v_bar_t170a = u_last_t170a.mean('lon'), v_last_t170a.mean('lon')
zke_t170a = float((0.5 * (u_bar_t170a**2 + v_bar_t170a**2)).sum().compute())
eke_t170a = float((0.5 * ((u_last_t170a - u_bar_t170a)**2 + (v_last_t170a - v_bar_t170a)**2)).mean('lon').sum().compute())
print(f"day 1000 eddy fraction: {eke_t170a / (zke_t170a + eke_t170a):.6f}")
""")

md(r"""
**A real, if partial, improvement over T85/T213 mode A.** Eddy
acceleration (~1.7e-6 m/s²) is now three orders of magnitude above the
T85 mode-A value (section 10: ~5e-10 m/s²), and comparable to mode B's
T85 result (~1.6e-6 m/s²) — finer resolution genuinely does unlock some
real eddy activity for mode A that coarser grids couldn't support,
consistent with the paper's own explanation for excluding 256×128. A
small, coherent equatorial feature is visible in the evolution plot by
day 350-1000 (a narrow alternating red/blue structure right at the
equator, upper atmosphere) that doesn't appear at T85/T213 at all.

**But it's still not the paper's result.** The dominant pattern at every
time checked remains the same broad, smooth, two-lobed structure T85/T213
showed — no widespread multi-jet breakup across mid-latitudes the way
Fig. 3 shows by day 278-347. The day-1000 eddy-KE fraction (0.8%) is
still two orders of magnitude below SpeedyWeather.jl's ~19% and well
below what a fully-transitioned multi-jet state would show. So resolution
alone, even matched exactly to the paper's own grid, isn't sufficient to
fully reproduce mode A's behavior in `dinosaur` — some combination of the
remaining setup differences (25 bar vs. the paper's much deeper implied
bottom pressure, hyperdiffusion order/strength, `dinosaur`'s IMEX-RK vs.
their leapfrog+Shapiro-filter time-stepping) is still doing something the
resolution fix alone doesn't address. Mode B, by contrast, achieved a
full multi-jet transition at the much coarser T85 — reinforcing that
forcing pattern/scale matters at least as much as grid resolution, exactly
as section 9 concluded.

Isca's own T170 mode-A run (300 days, capped per the resource-budget
finding in `WEEK_PLAN_2026-08-28.md`) is still in progress; the direct
`dinosaur`-vs-Isca comparison at matched resolution will be added once it
completes.
""")

# ---------------------------------------------------------------------------
md(r"""
## 12. T170 (paper resolution): dinosaur mode B

Launched immediately after mode A finished (same GPU, sequential — see
`WEEK_PLAN_2026-08-28.md`). Same question as section 11: does mode B's
striking T85 result (section 9 — full multi-jet breakup, ~99 m/s
equatorial superrotation) hold up, change, or strengthen at the paper's
own resolution?
""")

code(r"""
t170_modeB = load_run('lian_showman_modeB_t170_1000day')
print('grid:', t170_modeB.sizes['lon'], 'x', t170_modeB.sizes['lat'])
ke_t170b = t170_modeB['total_kinetic_energy'].values
print('all finite:', bool(np.isfinite(ke_t170b).all()))
for d in [50, 100, 300, 500, 700, 1000]:
    idx = int(np.argmin(np.abs(t170_modeB.time.values - d)))
    print(f"day {int(t170_modeB.time.values[idx]):4d}: total_kinetic_energy={ke_t170b[idx]:.3f}")
""")

code(r"""
target_days = [50, 300, 350, 1000]
sigma_t170b = t170_modeB.level.values
lat_t170b = t170_modeB.lat.values
ps_t170b = float(t170_modeB['surface_pressure'].mean())
p_bar_t170b = sigma_t170b * ps_t170b / 1e5

fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
for col_idx, td in enumerate(target_days):
    idx = int(np.argmin(np.abs(t170_modeB.time.values - td)))
    actual_day = int(t170_modeB.time.values[idx])
    u = t170_modeB['u'].isel(time=idx).mean('lon').compute().values
    ax = axes[col_idx]
    vmax = max(np.abs(np.nanmin(u)), np.abs(np.nanmax(u)), 1.0)
    pcm = ax.pcolormesh(lat_t170b, p_bar_t170b, u, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
    ax.set_yscale('log')
    ax.axhline(10, color='k', linestyle='--', lw=1)
    ax.set_title(f'day {actual_day}')
    ax.set_xlabel('latitude [deg]')
    fig.colorbar(pcm, ax=ax, shrink=0.85, label='u [m/s]')
axes[0].set_ylabel('pressure [bar]')
axes[0].invert_yaxis()  # sharey=True: invert once, not once per axis
fig.suptitle('dinosaur, T170, mode B: zonal-mean u evolution (cf. paper Fig. 4)', y=1.03)
plt.tight_layout()
plt.show()
""")

code(r"""
u_bar_t170b_last = t170_modeB['u'].isel(time=-1).mean('lon').compute()
eq_j_170 = int(np.argmin(np.abs(lat_t170b)))
p_target_idx_170 = int(np.argmin(np.abs(p_bar_t170b - 0.5)))
print(f"equatorial zonal-mean u at day 1000, p~{p_bar_t170b[p_target_idx_170]:.2f} bar: "
      f"{float(u_bar_t170b_last[p_target_idx_170, eq_j_170]):.1f} m/s")
print(f"max eastward equatorial u over the column: {float(u_bar_t170b_last[:, eq_j_170].max()):.1f} m/s "
      f"at p={p_bar_t170b[int(np.argmax(u_bar_t170b_last[:, eq_j_170].values))]:.2f} bar")
print(f"min (most retrograde) equatorial u over the column: {float(u_bar_t170b_last[:, eq_j_170].min()):.1f} m/s "
      f"at p={p_bar_t170b[int(np.argmin(u_bar_t170b_last[:, eq_j_170].values))]:.4f} bar")

window = t170_modeB.time.values >= (t170_modeB.time.values.max() - 200)
sub = t170_modeB.isel(time=window)
u_t170b, v_t170b = sub['u'].compute(), sub['v'].compute()
mom_flux_t170b = lsd.eddy_flux(u_t170b, v_t170b)
accel_t170b = lsd.meridional_divergence(mom_flux_t170b['total'], radius=RADIUS_JUP)
print(f"max |eddy accel| (T170, mode B) = {float(np.abs(accel_t170b).max()):.3e} m/s^2")

u_last_t170b = t170_modeB['u'].isel(time=-1)
v_last_t170b = t170_modeB['v'].isel(time=-1)
u_bar_170b, v_bar_170b = u_last_t170b.mean('lon'), v_last_t170b.mean('lon')
zke_170b = float((0.5 * (u_bar_170b**2 + v_bar_170b**2)).sum().compute())
eke_170b = float((0.5 * ((u_last_t170b - u_bar_170b)**2 + (v_last_t170b - v_bar_170b)**2)).mean('lon').sum().compute())
print(f"day 1000 eddy fraction: {eke_170b / (zke_170b + eke_170b):.6f}")
""")

md(r"""
**Mode B's headline behavior is confirmed, not just at T85: real, strong
eddy activity develops at T170 too** — eddy acceleration (~1.1e-5 m/s²) is
actually *higher* than the T85 mode-B value (~1.6e-6 m/s²) and lands right
in the paper's own reported ~10⁻⁵ m/s² range for actively-eddying cases
(section 10), the closest match to the paper's magnitude found in this
whole comparison so far. This is a real jet-formation signal, not
numerical noise, and it further reinforces section 9/11's standing
conclusion: mode B's forcing pattern (not resolution) is what unlocks
eddy activity — it does so robustly at both T85 and the paper's own T170.

**But the resulting equatorial jet structure looks different from T85,
not just a stronger/weaker version of the same thing.** T85 mode B
settled into a clean single-peaked ~99 m/s eastward jet centered on the
equator by day 1000. T170's equatorial column at day 1000 is far more
vertically structured: strong retrograde (westward) flow dominates the
upper atmosphere (down to roughly -96 m/s near the top of the domain,
still around -45 to -55 m/s through most of the upper column), and the
eastward jet is confined to a narrower mid-column band (peaking at only
~43 m/s around 0.5-0.7 bar) before reversing westward again below ~4 bar.
The zonal-mean u evolution figure shows this isn't a late-developing
artifact — the multi-sign structure is present by day 300 and persists.
Total KE is also still rising at day 1000 (1282→1458 between day 700 and
1000, not clearly plateaued the way T85's run had by the same point), so
part of this may be a resolution-dependent slower equilibration rather
than a genuinely different end state — a longer T170 run would help settle
this, not done here given the week's time budget.

**Bottom line**: mode B produces real, paper-magnitude eddy activity at
both resolutions — the clearest dinosaur-Isca-paper agreement point so
far — but the *detailed* vertical jet structure at T170 is not simply a
higher-fidelity version of the T85 result. Isca's own T170 mode-A run has
since completed (section 13); Isca's T170 mode B is now running, and the
matching dinosaur-vs-Isca structural comparison for mode B will show
whether Isca shares this same T170-specific vertical complexity or
whether it's `dinosaur`-specific.
""")

# ---------------------------------------------------------------------------
md(r"""
## 13. dinosaur vs. Isca, T170: mode A comparison

The first direct dinosaur-vs-Isca comparison at the paper's own resolution
and identical forcing setup (mode A, `p_forcing_top=10 bar`, 25 bar bottom
pressure, 512×256/T170 grid on both codebases). Isca's T170 mode-A run
(300 days, capped per the resource-budget decision in
`WEEK_PLAN_2026-08-28.md`) has now completed; `dinosaur`'s ran the full
1000 days (section 11). Comparing over the common 0-300 day window.
""")

code(r"""
isca_files_modeA = sorted(glob.glob('../../../../../isca_data/lian_showman_jupiter_modeA_t170_1000day/run*/atmos_10day.nc'))
isca_t170_modeA = xr.concat([xr.open_dataset(f, decode_times=False) for f in isca_files_modeA], dim='time').sortby('time')
isca_t170_modeA = isca_t170_modeA.assign_coords(
    time=('time', isca_t170_modeA.time.values - float(isca_t170_modeA.time.min()) + 10))

print('grid:', isca_t170_modeA.sizes['lon'], 'x', isca_t170_modeA.sizes['lat'])
print('all finite: temp =', bool(np.isfinite(isca_t170_modeA['temp'].values).all()),
      ', ucomp =', bool(np.isfinite(isca_t170_modeA['ucomp'].values).all()))

isca_ke_proxy = (0.5 * (isca_t170_modeA['ucomp']**2 + isca_t170_modeA['vcomp']**2)).mean(['lon', 'lat', 'pfull']).compute()
for d in [10, 50, 100, 150, 200, 250, 300]:
    idx = int(np.argmin(np.abs(isca_t170_modeA.time.values - d)))
    print(f"day~{d:3d}: domain-mean KE proxy = {float(isca_ke_proxy.isel(time=idx)):.4f}")
""")

md(r"""
Finite throughout, and the KE proxy plateaus cleanly by day ~200-250 (a
genuinely converged 300-day run, not a truncated transient) — reassuring
given the 300-day cap was a compute-budget decision, not a physical one.
""")

code(r"""
# zonal-mean u at day ~300 (last common point) -- dinosaur vs Isca, same colorbar/axis style
isca_lat = isca_t170_modeA.lat.values
isca_p_bar = isca_t170_modeA.pfull.values / 1000.0  # hPa -> bar

d_idx_300 = int(np.argmin(np.abs(t170_modeA.time.values - 300)))
i_idx_300 = int(np.argmin(np.abs(isca_t170_modeA.time.values - 300)))
d_u_300 = t170_modeA['u'].isel(time=d_idx_300).mean('lon').compute().values
i_u_300 = isca_t170_modeA['ucomp'].isel(time=i_idx_300).mean('lon').compute().values

fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
vmax = max(np.abs(d_u_300).max(), np.abs(i_u_300).max(), 1.0)
pcm0 = axes[0].pcolormesh(lat_t170a, p_bar_t170a, d_u_300, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
axes[0].set_title(f'dinosaur, day {int(t170_modeA.time.values[d_idx_300])}')
pcm1 = axes[1].pcolormesh(isca_lat, isca_p_bar, i_u_300, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
axes[1].set_title(f'Isca, day {int(isca_t170_modeA.time.values[i_idx_300])}')
for ax in axes:
    ax.set_yscale('log')
    ax.axhline(10, color='k', linestyle='--', lw=1)
    ax.set_xlabel('latitude [deg]')
axes[0].set_ylabel('pressure [bar]')
axes[0].invert_yaxis()  # sharey=True: invert once, not once per axis
fig.colorbar(pcm1, ax=axes, shrink=0.85, label='u [m/s]')
fig.suptitle('T170, mode A, day ~300: dinosaur vs. Isca zonal-mean u', y=1.03)
plt.show()
""")

code(r"""
# eddy diagnostics, both codebases, mode A, T170 -- same last-100-day window
# (Isca's fields are 10-day time-means, not instantaneous snapshots -- flagged as in
# section 9, so this understates any eddy signal shorter than ~10 days on the Isca side)
isca_window = isca_t170_modeA.time.values >= (isca_t170_modeA.time.values.max() - 100)
isca_sub = isca_t170_modeA.isel(time=isca_window)
isca_u_w = isca_sub['ucomp'].rename({'pfull': 'level'}).compute()
isca_v_w = isca_sub['vcomp'].rename({'pfull': 'level'}).compute()
isca_mom_flux = lsd.eddy_flux(isca_u_w, isca_v_w)
isca_accel = lsd.meridional_divergence(isca_mom_flux['total'], radius=RADIUS_JUP)

d_u_last, d_v_last = t170_modeA['u'].isel(time=d_idx_300), t170_modeA['v'].isel(time=d_idx_300)
d_u_bar_300, d_v_bar_300 = d_u_last.mean('lon'), d_v_last.mean('lon')
d_zke_300 = float((0.5 * (d_u_bar_300**2 + d_v_bar_300**2)).sum().compute())
d_eke_300 = float((0.5 * ((d_u_last - d_u_bar_300)**2 + (d_v_last - d_v_bar_300)**2)).mean('lon').sum().compute())

i_u_last, i_v_last = isca_t170_modeA['ucomp'].isel(time=i_idx_300), isca_t170_modeA['vcomp'].isel(time=i_idx_300)
i_u_bar_300, i_v_bar_300 = i_u_last.mean('lon'), i_v_last.mean('lon')
i_zke_300 = float((0.5 * (i_u_bar_300**2 + i_v_bar_300**2)).sum().compute())
i_eke_300 = float((0.5 * ((i_u_last - i_u_bar_300)**2 + (i_v_last - i_v_bar_300)**2)).mean('lon').sum().compute())

print(f"{'run':28s} {'max |eddy accel| (m/s^2)':>26s} {'day-300 eddy fraction':>22s}")
print(f"{'dinosaur, T170, mode A':28s} {float(np.abs(accel_t170a).max()):26.3e} {d_eke_300/(d_zke_300+d_eke_300):22.6f}")
print(f"{'Isca, T170, mode A':28s} {float(np.abs(isca_accel).max()):26.3e} {i_eke_300/(i_zke_300+i_eke_300):22.6f}")
""")

code(r"""
# speed comparison -- both codebases, T170, mode A
dinosaur_spd = 32181.4 / 1000  # s/day, full 1000-day run (section 11)
isca_steady_spd = 241.9  # s/day, segments 4-6 (post-warmup steady state)
isca_overall_spd = 92863.3 / 300  # s/day, full 300-day run including warmup segments

print(f"dinosaur: {dinosaur_spd:.2f} s/simulated-day (1000-day run, GPU)")
print(f"Isca:     {isca_steady_spd:.2f} s/simulated-day steady-state (32 cores), "
      f"{isca_overall_spd:.2f} s/day including early-segment warmup")
print(f"speed ratio (steady-state): {isca_steady_spd/dinosaur_spd:.1f}x")
""")

md(r"""
**For mode A, dinosaur and Isca agree closely — the clearest "yes" data
point for the standing question so far.** Both stay essentially laminar
at T170: eddy acceleration is at the same noise-floor magnitude on both
codebases (~1e-9-1e-6 m/s², vs. mode B's ~1e-5 seen in section 12), and
both show a near-zero equatorial jet (Isca's day-300 equatorial column
never exceeds ~0.2 m/s in either direction — essentially motionless,
even more extreme than `dinosaur`'s small T170 mode-A signal from section
11). The KE trajectory shape also matches: both show a fast initial rise
followed by a clean plateau, Isca's by day ~200-250. The zonal-mean u
structure comparison plot shows the same smooth, broad two-lobed pattern
on both codebases at day 300 — no qualitative disagreement.

**Speed**: `dinosaur` runs T170 mode A at ~32.2 s/simulated-day on the
GPU; Isca's steady-state rate (once past early-segment warmup/restart
overhead) is ~242 s/simulated-day on 32 CPU cores — **dinosaur is ~7.5x
faster** at this resolution. This is a real, measured number rather than
a repeat of an earlier session's rough estimate (~13-15x, measured at a
different resolution/setup) — worth keeping both in mind rather than
treating either as universal.

This one mode alone doesn't answer the standing question fully — mode A
is the case where *neither* codebase does much, so agreement here mostly
rules out a `dinosaur`-specific bug rather than confirming dinosaur
tracks Isca's actual dynamics. **The mode B comparison (Isca's T170 mode
B run in progress) is the more demanding test**, since that's the case
where real multi-jet/eddy activity actually develops — added once it
completes.
""")

# ---------------------------------------------------------------------------
md(r"""
## 14. dinosaur vs. Isca, T170: mode B comparison

The demanding test: mode B is the case where real eddy/jet activity
actually develops (sections 9/12), so agreement here is much more
informative than mode A's mutual-laminar agreement in section 13. Isca's
T170 mode B (300 days, same cap as mode A) has now completed. Comparing
at day ~300 on *both* codebases (not `dinosaur`'s day-1000 endpoint) for
a fair matched-time comparison, since Isca's run doesn't reach day 1000.
""")

code(r"""
isca_files_modeB = sorted(glob.glob('../../../../../isca_data/lian_showman_jupiter_modeB_t170_1000day/run*/atmos_10day.nc'))
isca_t170_modeB = xr.concat([xr.open_dataset(f, decode_times=False) for f in isca_files_modeB], dim='time').sortby('time')
isca_t170_modeB = isca_t170_modeB.assign_coords(
    time=('time', isca_t170_modeB.time.values - float(isca_t170_modeB.time.min()) + 10))

print('grid:', isca_t170_modeB.sizes['lon'], 'x', isca_t170_modeB.sizes['lat'])
print('all finite: temp =', bool(np.isfinite(isca_t170_modeB['temp'].values).all()),
      ', ucomp =', bool(np.isfinite(isca_t170_modeB['ucomp'].values).all()))

isca_ke_proxy_b = (0.5 * (isca_t170_modeB['ucomp']**2 + isca_t170_modeB['vcomp']**2)).mean(['lon', 'lat', 'pfull']).compute()
for d in [10, 50, 100, 150, 200, 250, 300]:
    idx = int(np.argmin(np.abs(isca_t170_modeB.time.values - d)))
    print(f"day~{d:3d}: domain-mean KE proxy = {float(isca_ke_proxy_b.isel(time=idx)):.4f}")
""")

md(r"""
Unlike mode A's clean plateau, **KE is still rising steeply at day 300**
(day 250 → 300 alone is a ~23% increase) — mode B is a genuinely slower-
equilibrating regime on Isca too, mirroring `dinosaur`'s own mode-B KE
trajectory (section 12: still rising at day 1000). Neither codebase's
mode-B run has reached a true equilibrium within its compute budget —
worth remembering when reading the structural comparison below as a
matched-*transient* comparison, not a matched-*equilibrium* one.
""")

code(r"""
d_idx_300b = int(np.argmin(np.abs(t170_modeB.time.values - 300)))
i_idx_300b = int(np.argmin(np.abs(isca_t170_modeB.time.values - 300)))
d_u_300b = t170_modeB['u'].isel(time=d_idx_300b).mean('lon').compute().values
i_u_300b = isca_t170_modeB['ucomp'].isel(time=i_idx_300b).mean('lon').compute().values
isca_lat_b = isca_t170_modeB.lat.values
isca_p_bar_b = isca_t170_modeB.pfull.values / 1000.0

fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
vmax = max(np.abs(d_u_300b).max(), np.abs(i_u_300b).max(), 1.0)
pcm0 = axes[0].pcolormesh(lat_t170b, p_bar_t170b, d_u_300b, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
axes[0].set_title(f'dinosaur, day {int(t170_modeB.time.values[d_idx_300b])}')
pcm1 = axes[1].pcolormesh(isca_lat_b, isca_p_bar_b, i_u_300b, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
axes[1].set_title(f'Isca, day {int(isca_t170_modeB.time.values[i_idx_300b])}')
for ax in axes:
    ax.set_yscale('log')
    ax.axhline(10, color='k', linestyle='--', lw=1)
    ax.set_xlabel('latitude [deg]')
axes[0].set_ylabel('pressure [bar]')
axes[0].invert_yaxis()  # sharey=True: invert once, not once per axis
fig.colorbar(pcm1, ax=axes, shrink=0.85, label='u [m/s]')
fig.suptitle('T170, mode B, day ~300: dinosaur vs. Isca zonal-mean u', y=1.03)
plt.show()
""")

code(r"""
# equatorial column detail + eddy diagnostics, both codebases, matched day ~300
eq_j_d = int(np.argmin(np.abs(lat_t170b)))
eq_j_i = int(np.argmin(np.abs(isca_lat_b)))
d_u_bar_300b = t170_modeB['u'].isel(time=d_idx_300b).mean('lon').compute()
i_u_bar_300b = isca_t170_modeB['ucomp'].isel(time=i_idx_300b).mean('lon').compute()

print(f"dinosaur day {int(t170_modeB.time.values[d_idx_300b])}: max eastward equatorial u = "
      f"{float(d_u_bar_300b[:, eq_j_d].max()):.2f} m/s at p={p_bar_t170b[int(np.argmax(d_u_bar_300b[:, eq_j_d].values))]:.2f} bar, "
      f"min = {float(d_u_bar_300b[:, eq_j_d].min()):.2f} m/s at p={p_bar_t170b[int(np.argmin(d_u_bar_300b[:, eq_j_d].values))]:.2f} bar")
print(f"Isca     day {int(isca_t170_modeB.time.values[i_idx_300b])}: max eastward equatorial u = "
      f"{float(i_u_bar_300b[:, eq_j_i].max()):.2f} m/s at p={isca_p_bar_b[int(np.argmax(i_u_bar_300b[:, eq_j_i].values))]:.2f} bar, "
      f"min = {float(i_u_bar_300b[:, eq_j_i].min()):.2f} m/s at p={isca_p_bar_b[int(np.argmin(i_u_bar_300b[:, eq_j_i].values))]:.2f} bar")

d_window = (t170_modeB.time.values >= 200) & (t170_modeB.time.values <= 300)
d_sub = t170_modeB.isel(time=d_window)
d_u_w, d_v_w = d_sub['u'].compute(), d_sub['v'].compute()
d_mom_flux_300 = lsd.eddy_flux(d_u_w, d_v_w)
d_accel_300 = lsd.meridional_divergence(d_mom_flux_300['total'], radius=RADIUS_JUP)

isca_window_b = isca_t170_modeB.time.values >= (isca_t170_modeB.time.values.max() - 100)
isca_sub_b = isca_t170_modeB.isel(time=isca_window_b)
isca_u_w_b = isca_sub_b['ucomp'].rename({'pfull': 'level'}).compute()
isca_v_w_b = isca_sub_b['vcomp'].rename({'pfull': 'level'}).compute()
isca_mom_flux_b = lsd.eddy_flux(isca_u_w_b, isca_v_w_b)
isca_accel_b = lsd.meridional_divergence(isca_mom_flux_b['total'], radius=RADIUS_JUP)

print()
print(f"{'run':28s} {'max |eddy accel| (m/s^2)':>26s}")
print(f"{'dinosaur, T170, mode B (day~300)':28s} {float(np.abs(d_accel_300).max()):26.3e}")
print(f"{'Isca, T170, mode B (day~300)':28s} {float(np.abs(isca_accel_b).max()):26.3e}")
""")

md(r"""
**Strong agreement at matched time, both quantitatively and structurally
— the best dinosaur/Isca match found in this whole comparison.** Both
codebases show the same qualitative equatorial jet at day ~300: a modest
eastward jet (dinosaur ~13 m/s, Isca ~11 m/s) peaking at almost exactly
the same depth (~1.1-1.2 bar), sitting above a westward flow of similar
magnitude and sign at greater depth (dinosaur ~-18 m/s at ~7.5 bar, Isca
~-22 m/s at ~9.4 bar). Eddy acceleration is within a factor of ~1.4 of
each other (~1.1e-5 vs ~1.5e-5 m/s²) — the closest quantitative match of
any comparison in this notebook. This is a genuinely demanding test
(mode B, the case with real dynamics) passed convincingly, not just the
mutual-laminar agreement of mode A.

**One honest caveat, not glossed over**: `dinosaur`'s own day-1000
endpoint (section 12) looks meaningfully different from this day-300
snapshot — a much stronger, more vertically complex equatorial structure
develops between day 300 and 1000 (strong retrograde flow near the top,
a higher eastward peak deeper down). Since Isca's run is capped at 300
days (compute-budget decision, `WEEK_PLAN_2026-08-28.md`), **whether Isca
would follow the same further evolution past day 300 is genuinely
unknown** — not chased further here, given the deliberate cap, but worth
flagging rather than implying the day-300 agreement extends to day 1000
by default.
""")

# ---------------------------------------------------------------------------
md(r"""
## 15. T170 (paper resolution): dinosaur mode C

Mode C is the paper's third forcing pattern: `dTy*(1-cos²(lat))`, smooth
equator-to-pole, **cold equator/hot poles — the opposite sign to mode A**
(section 9), with the same `dTy=8K` amplitude as mode A (the paper's own
mode-A/C value) and the same `p_forcing_top=10 bar` confinement as modes
A and B. Launched on both codebases only once mode A and B both "looked
sensible" per the plan's decision rule (`WEEK_PLAN_2026-08-28.md`).
`dinosaur`'s full 1000-day run has completed; Isca's 300-day-capped run
is still in progress.
""")

code(r"""
t170_modeC = load_run('lian_showman_modeC_t170_1000day')
print('grid:', t170_modeC.sizes['lon'], 'x', t170_modeC.sizes['lat'])
ke_t170c = t170_modeC['total_kinetic_energy'].values
print('all finite:', bool(np.isfinite(ke_t170c).all()))
for d in [50, 100, 300, 500, 700, 1000]:
    idx = int(np.argmin(np.abs(t170_modeC.time.values - d)))
    print(f"day {int(t170_modeC.time.values[idx]):4d}: total_kinetic_energy={ke_t170c[idx]:.3f}")
""")

code(r"""
target_days = [50, 300, 350, 1000]
sigma_t170c = t170_modeC.level.values
lat_t170c = t170_modeC.lat.values
ps_t170c = float(t170_modeC['surface_pressure'].mean())
p_bar_t170c = sigma_t170c * ps_t170c / 1e5

fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
for col_idx, td in enumerate(target_days):
    idx = int(np.argmin(np.abs(t170_modeC.time.values - td)))
    actual_day = int(t170_modeC.time.values[idx])
    u = t170_modeC['u'].isel(time=idx).mean('lon').compute().values
    ax = axes[col_idx]
    vmax = max(np.abs(np.nanmin(u)), np.abs(np.nanmax(u)), 1.0)
    pcm = ax.pcolormesh(lat_t170c, p_bar_t170c, u, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
    ax.set_yscale('log')
    ax.axhline(10, color='k', linestyle='--', lw=1)
    ax.set_title(f'day {actual_day}')
    ax.set_xlabel('latitude [deg]')
    fig.colorbar(pcm, ax=ax, shrink=0.85, label='u [m/s]')
axes[0].set_ylabel('pressure [bar]')
axes[0].invert_yaxis()  # sharey=True: invert once, not once per axis
fig.suptitle('dinosaur, T170, mode C: zonal-mean u evolution', y=1.03)
plt.tight_layout()
plt.show()
""")

code(r"""
window = t170_modeC.time.values >= (t170_modeC.time.values.max() - 200)
sub = t170_modeC.isel(time=window)
u_t170c, v_t170c = sub['u'].compute(), sub['v'].compute()
mom_flux_t170c = lsd.eddy_flux(u_t170c, v_t170c)
accel_t170c = lsd.meridional_divergence(mom_flux_t170c['total'], radius=RADIUS_JUP)
print(f"max |eddy accel| (T170, mode C) = {float(np.abs(accel_t170c).max()):.3e} m/s^2")

u_last_t170c = t170_modeC['u'].isel(time=-1)
v_last_t170c = t170_modeC['v'].isel(time=-1)
u_bar_t170c, v_bar_t170c = u_last_t170c.mean('lon'), v_last_t170c.mean('lon')
zke_t170c = float((0.5 * (u_bar_t170c**2 + v_bar_t170c**2)).sum().compute())
eke_t170c = float((0.5 * ((u_last_t170c - u_bar_t170c)**2 + (v_last_t170c - v_bar_t170c)**2)).mean('lon').sum().compute())
print(f"day 1000 eddy fraction: {eke_t170c / (zke_t170c + eke_t170c):.6f}")

eq_j_c = int(np.argmin(np.abs(lat_t170c)))
print(f"max eastward equatorial u at day 1000: {float(u_bar_t170c[:, eq_j_c].max()):.2f} m/s "
      f"at p={p_bar_t170c[int(np.argmax(u_bar_t170c[:, eq_j_c].values))]:.3f} bar")
print(f"min equatorial u at day 1000: {float(u_bar_t170c[:, eq_j_c].min()):.2f} m/s "
      f"at p={p_bar_t170c[int(np.argmin(u_bar_t170c[:, eq_j_c].values))]:.3f} bar")
""")

md(r"""
**Like mode B, and unlike mode A, mode C produces real, sustained eddy
activity** — eddy acceleration (~9.7e-6 m/s²) is comparable in magnitude
to mode B's T170 value (section 12: ~1.1e-5 m/s²) and, unlike mode B, the
day-1000 eddy-KE fraction (5.0%) has actually settled rather than still
climbing — the KE trajectory itself plateaus cleanly by day 700-1000
(100.3 → 102.0, essentially flat), a cleaner equilibration than either
mode A (weak throughout) or mode B (still rising at day 1000, section
12). This is consistent with mode C's inverted (cold-equator/hot-pole)
forcing being just as effective at breaking the smooth, laminar mode-A
state as mode B's banded forcing is — the two mechanisms clearly differ
(smooth-but-inverted vs. banded), but both destabilize the flow in a way
mode A's smooth-and-hot-equator pattern never does across any resolution
tried this session. The zonal-mean u evolution figure shows a structured,
evolving pattern very different from mode A's static two-lobed shape,
though — like both A and B — not a full match to the paper's own
multi-jet figures at a glance; a more careful comparison is deferred to
once Isca's mode-C run completes and the same dinosaur-vs-Isca structural
comparison used for modes A/B (sections 13-14) can be applied here too.

Isca's own T170 mode-C run (300 days, same cap as A/B) is still in
progress; the matching dinosaur-vs-Isca comparison will be added once it
completes, alongside a final Phase 1 wrap-up section.
""")

# ---------------------------------------------------------------------------
md(r"""
## 16. dinosaur vs. Isca, T170: mode C comparison

**This is the one real disagreement found in the whole T170 comparison.**
Isca's T170 mode C has completed; unlike modes A and B (sections 13-14),
the two codebases do *not* agree here.
""")

code(r"""
isca_files_modeC = sorted(glob.glob('../../../../../isca_data/lian_showman_jupiter_modeC_t170_1000day/run*/atmos_10day.nc'))
isca_t170_modeC = xr.concat([xr.open_dataset(f, decode_times=False) for f in isca_files_modeC], dim='time').sortby('time')
isca_t170_modeC = isca_t170_modeC.assign_coords(
    time=('time', isca_t170_modeC.time.values - float(isca_t170_modeC.time.min()) + 10))

print('grid:', isca_t170_modeC.sizes['lon'], 'x', isca_t170_modeC.sizes['lat'])
print('all finite: temp =', bool(np.isfinite(isca_t170_modeC['temp'].values).all()),
      ', ucomp =', bool(np.isfinite(isca_t170_modeC['ucomp'].values).all()))

isca_ke_proxy_c = (0.5 * (isca_t170_modeC['ucomp']**2 + isca_t170_modeC['vcomp']**2)).mean(['lon', 'lat', 'pfull']).compute()
for d in [10, 50, 100, 150, 200, 250, 300]:
    idx = int(np.argmin(np.abs(isca_t170_modeC.time.values - d)))
    print(f"day~{d:3d}: domain-mean KE proxy = {float(isca_ke_proxy_c.isel(time=idx)):.4f}")
""")

md(r"""
**Isca's mode C stays essentially laminar — its KE trajectory is nearly
indistinguishable from Isca's own mode A** (compare to section 13's KE
proxy table: both plateau around ~3.6 by day 250-300), despite mode C's
forcing being the *opposite sign* of mode A, not a weaker version of it.
This is not a "still developing, needs more time" situation either — the
plateau is as clean and early as mode A's.
""")

code(r"""
d_idx_300c = int(np.argmin(np.abs(t170_modeC.time.values - 300)))
i_idx_300c = int(np.argmin(np.abs(isca_t170_modeC.time.values - 300)))
d_u_300c = t170_modeC['u'].isel(time=d_idx_300c).mean('lon').compute().values
i_u_300c = isca_t170_modeC['ucomp'].isel(time=i_idx_300c).mean('lon').compute().values
isca_lat_c = isca_t170_modeC.lat.values
isca_p_bar_c = isca_t170_modeC.pfull.values / 1000.0

fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
vmax = max(np.abs(d_u_300c).max(), np.abs(i_u_300c).max(), 1.0)
pcm0 = axes[0].pcolormesh(lat_t170c, p_bar_t170c, d_u_300c, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
axes[0].set_title(f'dinosaur, day {int(t170_modeC.time.values[d_idx_300c])}')
pcm1 = axes[1].pcolormesh(isca_lat_c, isca_p_bar_c, i_u_300c, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
axes[1].set_title(f'Isca, day {int(isca_t170_modeC.time.values[i_idx_300c])}')
for ax in axes:
    ax.set_yscale('log')
    ax.axhline(10, color='k', linestyle='--', lw=1)
    ax.set_xlabel('latitude [deg]')
axes[0].set_ylabel('pressure [bar]')
axes[0].invert_yaxis()  # sharey=True: invert once, not once per axis
fig.colorbar(pcm1, ax=axes, shrink=0.85, label='u [m/s]')
fig.suptitle('T170, mode C, day ~300: dinosaur vs. Isca zonal-mean u -- note the mismatch', y=1.03)
plt.show()
""")

code(r"""
# eddy diagnostics, matched day ~300 -- same recipe as sections 13-14
isca_window_c = isca_t170_modeC.time.values >= (isca_t170_modeC.time.values.max() - 100)
isca_sub_c = isca_t170_modeC.isel(time=isca_window_c)
isca_u_w_c = isca_sub_c['ucomp'].rename({'pfull': 'level'}).compute()
isca_v_w_c = isca_sub_c['vcomp'].rename({'pfull': 'level'}).compute()
isca_mom_flux_c = lsd.eddy_flux(isca_u_w_c, isca_v_w_c)
isca_accel_c = lsd.meridional_divergence(isca_mom_flux_c['total'], radius=RADIUS_JUP)

d_window_c = (t170_modeC.time.values >= 200) & (t170_modeC.time.values <= 300)
d_sub_c = t170_modeC.isel(time=d_window_c)
d_u_w_c, d_v_w_c = d_sub_c['u'].compute(), d_sub_c['v'].compute()
d_mom_flux_300c = lsd.eddy_flux(d_u_w_c, d_v_w_c)
d_accel_300c = lsd.meridional_divergence(d_mom_flux_300c['total'], radius=RADIUS_JUP)

print(f"{'run':28s} {'max |eddy accel| (m/s^2)':>26s}")
print(f"{'dinosaur, T170, mode C (day~300)':28s} {float(np.abs(d_accel_300c).max()):26.3e}")
print(f"{'Isca, T170, mode C (day~300)':28s} {float(np.abs(isca_accel_c).max()):26.3e}")
print(f"ratio: {float(np.abs(d_accel_300c).max()) / float(np.abs(isca_accel_c).max()):.0f}x")
""")

md(r"""
**A real, substantial disagreement — not noise, not a config error.**
Verified directly: the dinosaur and Isca mode-C driver scripts differ
from their mode-A counterparts *only* in `mode='C'`/`giant_mode='C'` (same
`dTy=8K`, same `p_forcing_top`/`p_forcing_top_giant=10 bar`, same
everything else) — this genuinely isolates the forcing-pattern effect,
not a hidden setup difference. At matched day 300, dinosaur's eddy
acceleration is roughly 800x larger than Isca's (~2.9e-6 vs. ~3.7e-9
m/s²) — Isca's mode C is statistically indistinguishable from its own
mode A (section 13), while dinosaur's mode C is already showing real,
growing dynamics by the same point (heading toward section 15's day-1000
value, ~9.7e-6 m/s²).

**No confident explanation yet — flagged honestly rather than
speculated into a false certainty.** Two things are worth noting without
claiming either is proven: (1) mode B, the case that's *robustly*
unstable on both codebases (section 14), agreed closely — the
disagreement seems specific to marginal cases (mode A and now mode C),
where small numerical differences between the codebases (hyperdiffusion
order/strength, `dinosaur`'s IMEX-RK vs. Isca's leapfrog+Robert-filter
time-stepping — both flagged as open, untested hypotheses back in
section 6/9) could plausibly tip a marginally-unstable configuration one
way or the other. (2) Mode A showed the same *direction* of disagreement
at a much smaller scale (dinosaur's eddy accel ~2x Isca's in section 13),
so this may be a systematic tendency — `dinosaur` slightly more prone to
developing eddy activity from smooth forcing patterns than Isca is — not
a one-off. Neither hypothesis is tested here; doing so would mean
isolating hyperdiffusion or time-stepping on one codebase while holding
the other fixed, which is real follow-up work, not something to chase
further during this autonomous week per the plan's own decision rules.

**This changes the standing verdict from a clean "yes" to a real, honest
"mostly yes, with one important caveat"** — see the revised summary in
the open-questions section below.
""")

# ---------------------------------------------------------------------------
md(r"""
## 17. Open questions / next steps

- **Answering Stephen's standing question: do dinosaur and Isca behave
  similarly enough to use dinosaur going forward? Mostly yes, with one
  real, unresolved caveat — revised after mode C (section 16).** Mode A:
  both codebases stay essentially laminar at T170, agreeing at the
  noise-floor level, though dinosaur's is already the larger of the two
  by a small factor (section 13). Mode B — the demanding test, since
  that's where real dynamics robustly develops on both codebases — shows
  the closest quantitative match found anywhere in this notebook: matched
  equatorial jet depth and sign structure, eddy acceleration within a
  factor of ~1.4 (section 14). **Mode C breaks the pattern**: dinosaur
  develops substantial eddy activity (comparable in magnitude to mode B),
  while Isca stays just as laminar as its own mode A — an ~800x gap in
  eddy acceleration at matched time, verified not to be a config or
  analysis error (section 16). Taken together: **the two codebases agree
  well whenever the forcing pattern is either clearly stable (mode A,
  small gap) or robustly unstable on both (mode B) — the disagreement
  shows up specifically in a marginal case (mode C)**, where the direction
  of the mode-A gap (dinosaur slightly more active) grows into a
  qualitative difference (active vs. laminar). No confident root cause
  identified — hyperdiffusion and time-stepping differences are plausible
  but untested (section 16). **Practical takeaway for Stephen**: dinosaur
  is well-supported for robustly unstable regimes (mode B, and by
  extension the actual Phase 3 science question, since the poster's own
  polar-enhanced-flux finding is a strong perturbation, not a marginal
  one) and for the ~7.5x GPU speed advantage this unlocks (section 13);
  but results from marginal/weakly-forced configurations should be
  treated with more caution until the mode A/C discrepancy is understood
  — not a reason to stop using dinosaur, but a reason to sanity-check
  marginal results against Isca before trusting them at face value.
  **Mode C decision (per the plan's decision rule, remaining-steps #4):**
  dinosaur A+B and Isca A+B were both in hand and "looked sensible" when
  mode C was launched — the disagreement only became visible once mode
  C's results came in, which is itself informative (the low-bar decision
  rule correctly avoided blocking progress on a check that couldn't have
  caught this in advance).
- **Newest, biggest finding: mode B produces real, paper-magnitude eddy
  activity at both T85 and the paper's own T170 resolution, while mode A
  never does at any resolution tried (T85/T213/T170) — the isolation
  question from the previous bullet is now settled.** Section 11
  (T170 mode A, with the `p_forcing_top` confinement applied for the
  first time) still shows only a small, partial eddy signal (~1.7e-6 m/s²,
  no multi-jet breakup); section 12 (T170 mode B) shows a *stronger*
  eddy acceleration than T85 mode B (~1.1e-5 m/s² vs. ~1.6e-6 m/s²) and
  lands in the paper's own reported magnitude range. Since T170 mode A
  *does* have `p_forcing_top` and still stays weak, the shallow-forcing
  confinement alone isn't what makes mode B special — the banded
  `cos²(8·lat)` forcing pattern itself is the dominant factor. One new
  wrinkle, not yet resolved: T170 mode B's actual equatorial jet
  structure is more vertically complex than T85's clean single eastward
  peak (section 12 has the detail) — so "T170 confirms T85" is true for
  the eddy-activity headline but not for the fine jet structure yet.
  (T213 mode B was separately launched and paused mid-run, in favor of
  prioritizing the T170 paper-resolution comparison — its day-50
  checkpoint is preserved and resumable if a T213 data point becomes
  useful later, but it's not part of the current record.)
- **T85 pole instability: fixed** (section 3.5) — per-field hyperdiffusion
  (aggressive divergence-specific del² damping, SPEEDY/jax-gcm style)
  produces a clean 1000-day equilibration with the pole/equator eddy-KE
  signature genuinely reversed, not just suppressed. The leapfrog+
  Robert-filter structural-damping hypothesis (section 6) is now less
  likely to be the primary explanation, given a much simpler filter-
  architecture fix worked without touching the time-stepping scheme at all.
- **Biggest open question, partially resolved: is T85's near-zero eddy KE
  actually the anomaly, or is SpeedyWeather.jl's eddy activity the
  anomaly?** Three independently-implemented setups — `dinosaur`'s
  original per-field filter, `dinosaur`'s del⁸ Isca-like filter, and
  Isca's own spectral core — all agree on near-zero eddy KE at T85 for
  identical Lian-Showman forcing. SpeedyWeather.jl, run from a badly
  wrong Earth-Jablonowski initial condition, showed ~19% instead.
  **Decisive test now done**: re-running from a clean, isothermal
  Jupiter-consistent IC (section 9's table,
  `speedyweather_jupiter/lian_showman_long_run_clean_ic.jl`) drops the
  day-1000 eddy fraction to ~14% — a real effect of the bad IC, but not
  the whole story. SpeedyWeather.jl still sustains an order of magnitude
  (or more) more eddy activity than every other codebase/filter
  combination tried. **Not fully resolved**: the residual discrepancy
  could still be a genuine `dinosaur`/Isca overdamping issue, a
  SpeedyWeather.jl-specific dynamical difference (leapfrog time-stepping,
  its own always-on hyperdiffusion — section 8 has more on this), or
  something else not yet identified. De-prioritized per Stephen's
  explicit instruction ("I am certainly interested in the speedyweather
  result, but less so now") in favor of the T170 paper-resolution
  comparison — flagged here for a future look rather than chased further
  during the autonomous week.
- **T85's near-zero eddy KE is not explained by hyperdiffusion order —
  tested and ruled out.** `dinosaur`'s per-field divergence filter (del²,
  2h) is far less scale-selective than SpeedyWeather's/Isca's del⁴-del⁸
  schemes, damping l~20 (eddy-relevant) motion on a ~1.5-day timescale
  where the higher-order alternatives leave it untouched for centuries — a
  real, quantified difference (still worth keeping in mind for future
  filter tuning). But re-running T85 with a uniform del⁸ filter (matching
  Isca's configuration, removing that collateral damping entirely)
  produced an almost *identical* KE trajectory and still ~0.003% eddy KE
  at day 1000 — stable, but no eddy pickup at all. Combined with the
  finding above, resolution/genuine-physics now looks like a more likely
  explanation than filter choice for why T85 stays laminar across every
  properly-initialized codebase tried.
- **T213 retest: the original pole-concentrated failure is gone, but not a
  clean "fully fixed" story** (section 4 addendum) — the fastest-crashing
  configuration before (day ~200-250) now runs the full 1000 days finite,
  with no pole-concentrated eddy KE at any point checked. But it develops
  real, substantial eddy activity along the jet flanks after day ~650-700
  that T85 never shows at all at the same duration — low-wavenumber,
  resolution-dependent onset (more consistent with actually resolving a
  real jet instability than with grid-scale noise), but not yet possible
  to fully rule out a still-too-weak (untuned-for-Jupiter) filter allowing
  a slower numerical mode to grow instead. Needs either a longer run or a
  T213 filter-strength sweep to settle which.
- The Held-Suarez low-dTy case (section 5) predates the fix and is still
  informative as a forcing-isolation result, but doesn't need revisiting
  given section 3.5's direct resolution.
- SpeedyWeather.jl comparison (section 7): the full 1000-day Lian-Showman
  run completed with no pole-instability signature at any point checked
  (pole/equator eddy-KE ratio ~0.007, even better than `dinosaur`'s fixed
  run) — but domain KE was still gently rising at day 1000, not yet fully
  converged, and its initial condition was subsequently found to be badly
  wrong for Jupiter (see the bullet above and section 8's day-20
  correction) — treat the "still rising KE" observation as possibly
  contaminated by slow adjustment from that bad start, not confirmed
  ordinary physical spin-up as originally assumed.
- Isca comparison (section 8): both the 20-day speed benchmark and the
  full 1000-day dynamical run completed successfully — 32 CPU cores land
  in the same per-step ballpark as SpeedyWeather.jl's GPU run, and its
  zonal-mean structure/eddy-KE at day 1000 matches `dinosaur`'s rather
  than SpeedyWeather.jl's (see the reframing bullet above).
- Stephen's stated longer-term goal — a 1000-day run at the higher T213
  resolution on `dinosaur` — is now complete and confirmed stable.
- Follow-up: neither `dinosaur` nor SpeedyWeather.jl currently stop early
  on going non-finite (NaN propagates silently and the run keeps burning
  compute) — adding an early-stop-and-flag on both sides is queued as a
  follow-up task.
""")

# ---------------------------------------------------------------------------
md(r"""
## 18. Vertical level comparison: dinosaur vs. Isca at T170

Both codebases use 60 levels at T170 (all comparisons above), but from
different level-generation formulas — `dinosaur`'s
`SigmaCoordinates.equidistant_log` (log-spaced in sigma) vs. Isca's
`uneven_sigma` (`scale_heights=6.0, exponent=7.5, surf_res=0.5`). Same
*count*, deliberately not verified until now whether that also means
similar *placement* — specifically, whether both resolve the ~1 bar
region (where most of the reported jet/eddy structure in this notebook
sits) comparably.
""")

code(r"""
import dinosaur

# dinosaur: reconstruct the exact vertical grid used by the T170 runs
vertical_d = dinosaur.sigma_coordinates.SigmaCoordinates.equidistant_log(60, 11)
ps_bar = 25.0  # both codebases target 25 bar; actual mean ps is within 0.003% of this
p_half_d = vertical_d.boundaries * ps_bar
p_full_d = vertical_d.centers * ps_bar

# Isca: reconstruct from the actual saved bk/pk hybrid-coordinate coefficients
# (p_half = pk + bk*ps), not re-derived from the uneven_sigma formula by hand
isca_grid = xr.open_dataset('../../../../../isca_data/lian_showman_jupiter_modeA_t170_1000day/run0001/atmos_10day.nc')
p_half_i = (isca_grid.pk.values + isca_grid.bk.values * (ps_bar * 1e5)) / 1e5
p_full_i = isca_grid.pfull.values / 1000.0  # hPa -> bar

print(f"n_levels: dinosaur={len(p_full_d)}, Isca={len(p_full_i)}")
print(f"top level:    dinosaur={p_full_d[0]:.2e} bar, Isca={p_full_i[0]:.2e} bar")
print(f"bottom level: dinosaur={p_full_d[-1]:.3f} bar, Isca={p_full_i[-1]:.3f} bar")
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

for ax, ylim, title in [(axes[0], (25, 1e-5), 'full column'), (axes[1], (3, 0.3), 'zoomed near 1 bar')]:
    ax.plot(np.arange(len(p_full_d)), p_full_d, 'o-', ms=3, label='dinosaur')
    ax.plot(np.arange(len(p_full_i)), p_full_i, 's-', ms=3, label='Isca')
    ax.axhline(1.0, color='gray', ls='--', lw=1)
    ax.set_yscale('log')
    ax.set_ylim(*ylim)
    ax.set_xlabel('level index (0=top)')
    ax.set_title(title)
    ax.legend()
axes[0].set_ylabel('pressure [bar]')
fig.suptitle('T170 vertical grids: dinosaur vs. Isca (25 bar surface)', y=1.02)
plt.tight_layout()
plt.show()
""")

md(r"""
Both grids are finer near the top and coarser at depth (as expected for
any sigma-like coordinate), and the two curves track each other closely
across the whole column — no sign of one codebase concentrating levels
in a systematically different part of the atmosphere overall.
""")

code(r"""
# Resolving power specifically at ~1 bar: which level sits closest, and how
# thick is its layer (both in linear pressure and in log-pressure, since a
# quasi-log-spaced grid is arguably better characterized by dlnp)
k_d = int(np.argmin(np.abs(p_full_d - 1.0)))
k_i = int(np.argmin(np.abs(p_full_i - 1.0)))

dp_d = p_half_d[k_d + 1] - p_half_d[k_d]
dlnp_d = np.log(p_half_d[k_d + 1]) - np.log(p_half_d[k_d])
dp_i = p_half_i[k_i + 1] - p_half_i[k_i]
dlnp_i = np.log(p_half_i[k_i + 1]) - np.log(p_half_i[k_i])

print(f"dinosaur: level {k_d} at p={p_full_d[k_d]:.3f} bar, layer [{p_half_d[k_d]:.3f}, {p_half_d[k_d+1]:.3f}] bar, "
      f"dp={dp_d:.3f} bar, dlnp={dlnp_d:.3f}")
print(f"Isca:     level {k_i} at p={p_full_i[k_i]:.3f} bar, layer [{p_half_i[k_i]:.3f}, {p_half_i[k_i+1]:.3f}] bar, "
      f"dp={dp_i:.3f} bar, dlnp={dlnp_i:.3f}")
print()
print(f"levels within a factor of 2 of 1 bar (0.5-2 bar): "
      f"dinosaur={int(np.sum((p_full_d >= 0.5) & (p_full_d <= 2.0)))}, "
      f"Isca={int(np.sum((p_full_i >= 0.5) & (p_full_i <= 2.0)))}")
""")

md(r"""
**Answer: yes, comparably — Isca is modestly finer right at 1 bar, but
not by a large margin.** At the level nearest 1 bar, `dinosaur`'s layer
spans [0.87, 1.05] bar (Δp≈0.18 bar, Δln(p)≈0.19) while Isca's spans
[0.96, 1.12] bar (Δp≈0.16 bar, Δln(p)≈0.16) — Isca's layer is about 15%
thinner in log-pressure terms at this specific level. Isca also has
somewhat more levels within a factor of 2 of 1 bar (0.5–2 bar): 9 vs.
`dinosaur`'s 7 — a real, if modest, difference in local resolution, not
just at the single nearest level. Not large enough on its own to
plausibly explain any of the dinosaur-vs-Isca discrepancies found
elsewhere in this notebook (e.g. mode C, section 16) — a ~30% difference
in local level count is a much smaller effect than an ~800x gap in eddy
acceleration — but worth keeping in mind as a genuine, quantified
asymmetry rather than assuming the two grids are equivalent near 1 bar.
""")

# ---------------------------------------------------------------------------
md(r"""
## 19. Mode A T170 with the lower model top: does 1 bar change?

Section 18 found dinosaur's lower model top (`SCALE_HEIGHTS` 11 -> 6,
matching Isca's actual top instead of resolving three unforced decades
above it) tightens near-1-bar resolution as a side effect: 13 vs. the old
grid's 7 levels within a factor of 2 of 1 bar. Stephen's question: does
that finer resolution actually change eddy behavior there? Rerun of
`run_lian_showman_modeA_t170_1000day.py` (full 1000 days, otherwise
identical setup) against the existing old-top run from section 11.
""")

code(r"""
t170_modeA_lowtop = load_run('lian_showman_modeA_t170_lowtop_1000day')
print('grid:', t170_modeA_lowtop.sizes['lon'], 'x', t170_modeA_lowtop.sizes['lat'],
      'x', t170_modeA_lowtop.sizes['level'], 'levels')
ke_lowtop = t170_modeA_lowtop['total_kinetic_energy'].values
print('all finite:', bool(np.isfinite(ke_lowtop).all()))
for d in [50, 100, 300, 500, 700, 1000]:
    idx = int(np.argmin(np.abs(t170_modeA_lowtop.time.values - d)))
    print(f"day {int(t170_modeA_lowtop.time.values[idx]):4d}: total_kinetic_energy={ke_lowtop[idx]:.3f}")
""")

code(r"""
target_days = [50, 300, 350, 1000]
sigma_lowtop = t170_modeA_lowtop.level.values
lat_lowtop = t170_modeA_lowtop.lat.values
ps_lowtop = float(t170_modeA_lowtop['surface_pressure'].mean())
p_bar_lowtop = sigma_lowtop * ps_lowtop / 1e5

fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
for col_idx, td in enumerate(target_days):
    idx = int(np.argmin(np.abs(t170_modeA_lowtop.time.values - td)))
    actual_day = int(t170_modeA_lowtop.time.values[idx])
    u = t170_modeA_lowtop['u'].isel(time=idx).mean('lon').compute().values
    ax = axes[col_idx]
    vmax = max(np.abs(np.nanmin(u)), np.abs(np.nanmax(u)), 1.0)
    pcm = ax.pcolormesh(lat_lowtop, p_bar_lowtop, u, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
    ax.set_yscale('log')
    ax.set_title(f'day {actual_day}')
    ax.set_xlabel('latitude [deg]')
    fig.colorbar(pcm, ax=ax, shrink=0.85, label='u [m/s]')
axes[0].set_ylabel('pressure [bar]')
axes[0].invert_yaxis()  # sharey=True: invert once, not once per axis
fig.suptitle('dinosaur, T170, mode A, low top (SCALE_HEIGHTS=6): zonal-mean u evolution', y=1.03)
plt.tight_layout()
plt.show()
""")

code(r"""
# Same eddy diagnostics as section 11, but also evaluated AT the level nearest
# 1 bar specifically (not just the column max), since that's the resolution
# that actually changed -- a column-max comparison alone could miss a
# level-specific effect, or attribute a change to the wrong level entirely.
def eddy_stats_at_1bar(ds, p_bar):
    window = ds.time.values >= (ds.time.values.max() - 200)
    sub = ds.isel(time=window)
    u_w, v_w = sub['u'].compute(), sub['v'].compute()
    mom_flux = lsd.eddy_flux(u_w, v_w)
    accel = lsd.meridional_divergence(mom_flux['total'], radius=RADIUS_JUP).compute().values
    k1bar = int(np.argmin(np.abs(p_bar - 1.0)))
    return {
        'k1bar': k1bar, 'p_at_k1bar': p_bar[k1bar],
        'accel_at_1bar': float(np.abs(accel[k1bar]).max()),
        'accel_max_overall': float(np.abs(accel).max()),
        'k_of_max': int(np.unravel_index(np.argmax(np.abs(accel)), accel.shape)[0]),
    }

stats_old = eddy_stats_at_1bar(t170_modeA, p_bar_t170a)
stats_new = eddy_stats_at_1bar(t170_modeA_lowtop, p_bar_lowtop)

u_last_lt, v_last_lt = t170_modeA_lowtop['u'].isel(time=-1), t170_modeA_lowtop['v'].isel(time=-1)
u_bar_lt, v_bar_lt = u_last_lt.mean('lon'), v_last_lt.mean('lon')
zke_lt = float((0.5 * (u_bar_lt**2 + v_bar_lt**2)).sum().compute())
eke_lt = float((0.5 * ((u_last_lt - u_bar_lt)**2 + (v_last_lt - v_bar_lt)**2)).mean('lon').sum().compute())

print(f"{'run':32s} {'p @ nearest-1bar level':>22s} {'|eddy accel| @1bar':>20s} "
      f"{'max |eddy accel| overall':>26s} {'day-1000 eddy fraction':>24s}")
print(f"{'dinosaur, old top (SH=11)':32s} {stats_old['p_at_k1bar']:22.4f} "
      f"{stats_old['accel_at_1bar']:20.3e} {stats_old['accel_max_overall']:26.3e} "
      f"{eke_t170a/(zke_t170a+eke_t170a):24.6f}")
print(f"{'dinosaur, low top (SH=6)':32s} {stats_new['p_at_k1bar']:22.4f} "
      f"{stats_new['accel_at_1bar']:20.3e} {stats_new['accel_max_overall']:26.3e} "
      f"{eke_lt/(zke_lt+eke_lt):24.6f}")
""")

code(r"""
# Direct overlay: zonal-mean u at the level nearest 1 bar, day 1000, both grids
fig, ax = plt.subplots(figsize=(7, 5))
u_old_1bar = t170_modeA['u'].isel(time=-1, level=stats_old['k1bar']).mean('lon').compute()
u_new_1bar = t170_modeA_lowtop['u'].isel(time=-1, level=stats_new['k1bar']).mean('lon').compute()
ax.plot(lat_t170a, u_old_1bar, label=f"old top (p={stats_old['p_at_k1bar']:.3f} bar)")
ax.plot(lat_lowtop, u_new_1bar, label=f"low top (p={stats_new['p_at_k1bar']:.3f} bar)")
ax.set_xlabel('latitude [deg]')
ax.set_ylabel('zonal-mean u [m/s]')
ax.legend()
ax.set_title('Mode A, T170, day 1000: zonal-mean u nearest 1 bar')
plt.tight_layout()
plt.show()
""")

md(r"""
**Yes, it changes 1-bar behavior — but the opposite way finer resolution
might suggest: the low-top run is *more* laminar, not less.** Day-1000
column-integrated eddy-KE fraction drops from 0.82% (old top) to 0.02%
(low top) — a ~36x reduction — and eddy acceleration evaluated specifically
at the level nearest 1 bar drops by almost three orders of magnitude
(1.7e-7 -> 2.7e-10 m/s²). The zonal-mean-u-at-1-bar overlay shows both
runs settle into the same smooth, essentially featureless meridional
profile — the low-top version is just even smoother, with none of the old
run's small residual wiggle.

The column-max eddy acceleration also moves: both runs peak in the deep
atmosphere (~11 bar) rather than near 1 bar in either case, but the peak
value itself falls by an order of magnitude too (1.7e-6 -> 1.2e-7 m/s²)
with the lower top — so this isn't a 1-bar-specific effect, it's a
domain-wide reduction in eddy activity.

**A plausible reading**: mode A's small residual eddy signal in the old,
tall-topped run may have been partly seeded or amplified by the upper
~3 unforced decades (2e-4 to ~0.03 bar) that the low top removes entirely
— e.g. wave reflection or activity near that distant model top/sponge
layer, rather than genuine dynamics at the 1 bar level itself. If so, the
low-top run's *smoother* 1-bar structure is arguably the more trustworthy
one, not a resolution-driven improvement that got lost. Either way, this
rules out "finer 1-bar resolution alone unlocks more eddy activity" as an
explanation for mode A/C's standing disagreement with the paper (section
17) — if anything it points the other direction, and away from resolution
as the missing ingredient entirely, back toward the paper's own
MITgcm-numerics caveat (section 9) as the more likely explanation.
""")

# ---------------------------------------------------------------------------
md(r"""
## 20. Three-way comparison: does the lower model top resolve mode A's dinosaur-vs-Isca gap?

Section 13 already found mode A's dinosaur-vs-Isca agreement close (both
laminar, same noise-floor magnitude) but not exact -- dinosaur's small
residual eddy signal was already the larger of the two. Section 19 found
the lower model top makes dinosaur's own mode A *more* laminar, not less.
Putting all three together directly, at the same day (~300, Isca's cap) on
the same axes, per Stephen's request while the mode C low-top run (the
case with the *large*, ~800x gap) is still in progress.
""")

code(r"""
d_idx_300_lowtop = int(np.argmin(np.abs(t170_modeA_lowtop.time.values - 300)))
u_lowtop_300 = t170_modeA_lowtop['u'].isel(time=d_idx_300_lowtop).mean('lon').compute().values

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
vmax = max(np.abs(d_u_300).max(), np.abs(i_u_300).max(), np.abs(u_lowtop_300).max(), 1.0)

panels = [
    (axes[0], lat_t170a, p_bar_t170a, d_u_300, f'dinosaur, old top, day {int(t170_modeA.time.values[d_idx_300])}'),
    (axes[1], lat_lowtop, p_bar_lowtop, u_lowtop_300, f'dinosaur, low top, day {int(t170_modeA_lowtop.time.values[d_idx_300_lowtop])}'),
    (axes[2], isca_lat, isca_p_bar, i_u_300, f'Isca, day {int(isca_t170_modeA.time.values[i_idx_300])}'),
]
for ax, lat, p_bar, u, title in panels:
    pcm = ax.pcolormesh(lat, p_bar, u, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
    ax.set_yscale('log')
    ax.axhline(10, color='k', linestyle='--', lw=1)
    ax.set_title(title)
    ax.set_xlabel('latitude [deg]')
axes[0].set_ylabel('pressure [bar]')
axes[0].invert_yaxis()  # sharey=True: invert once, not once per axis
fig.colorbar(pcm, ax=axes, shrink=0.85, label='u [m/s]')
fig.suptitle('T170, mode A, day ~300: dinosaur (old/low top) vs. Isca zonal-mean u', y=1.03)
plt.show()

eddy_frac_isca_300 = i_eke_300 / (i_zke_300 + i_eke_300)
eddy_frac_old_300 = d_eke_300 / (d_zke_300 + d_eke_300)
stats_lowtop_300 = eddy_stats_at_1bar(t170_modeA_lowtop.isel(time=slice(0, d_idx_300_lowtop + 1)), p_bar_lowtop)
print(f"day-300 eddy KE fraction  -- dinosaur old top: {eddy_frac_old_300:.6f}, Isca: {eddy_frac_isca_300:.6f}")
print(f"max |eddy accel| (m/s^2) -- dinosaur old top: {float(np.abs(accel_t170a).max()):.3e}, "
      f"Isca: {float(np.abs(isca_accel).max()):.3e}")
""")

md(r"""
**No -- the lower model top does not close mode A's small residual
dinosaur-vs-Isca gap, because there was never much of a gap at this day to
close.** All three panels show the same smooth, broad two-lobed pattern
with no qualitative disagreement -- exactly section 13's finding, now with
the low-top run included. The low-top run's day-1000 eddy activity is
lower than the old-top run's (section 19), consistent with that section's
own reading (the tall old top's unforced upper decades were adding a small
amount of extra residual noise, not real 1-bar dynamics) -- if anything
this moves dinosaur slightly *closer* to Isca's essentially-zero eddy
signal, not further away, but the effect is small relative to mode A's
already-close baseline agreement. This is a genuinely different situation
from mode C, where the gap is large (~800x) and worth testing directly --
that comparison is next, once the mode C low-top run completes.
""")

# ---------------------------------------------------------------------------
md(r"""
### 20b. Zonal-mean T and u at 1 bar, mode A, all three cases

Per Stephen's request: the 1-bar level specifically, as a function of
latitude, dinosaur old top / dinosaur low top / Isca on the same axes --
mirrors the equivalent plot already done for the grey-radiation
matched-config comparison (`grey_radiation_results_log.ipynb` section 8f).
""")

code(r"""
def nearest_level_dino_lian(ds, target_bar, p_bar):
    k = int(np.argmin(np.abs(p_bar - target_bar)))
    return k, p_bar[k]

def nearest_level_isca_lian(p_bar, target_bar=1.0):
    k = int(np.argmin(np.abs(p_bar - target_bar)))
    return k, p_bar[k]

def plot_1bar_t_u_threeway(dino_old, dino_low, isca_ds, p_bar_old, p_bar_low, isca_p_bar,
                            day_old, day_low, day_isca, title_suffix):
    k_old, p_old = nearest_level_dino_lian(dino_old, 1.0, p_bar_old)
    k_low, p_low = nearest_level_dino_lian(dino_low, 1.0, p_bar_low)
    k_isca, p_isca = nearest_level_isca_lian(isca_p_bar, 1.0)
    print(f'dinosaur old top: nearest level to 1 bar is {p_old:.3f} bar')
    print(f'dinosaur low top: nearest level to 1 bar is {p_low:.3f} bar')
    print(f'Isca:             nearest level to 1 bar is {p_isca:.3f} bar')

    idx_old = int(np.argmin(np.abs(dino_old.time.values - day_old)))
    idx_low = int(np.argmin(np.abs(dino_low.time.values - day_low)))
    idx_isca = int(np.argmin(np.abs(isca_ds.time.values - day_isca)))

    t_old = dino_old['temperature'].isel(time=idx_old, level=k_old).mean('lon').compute().values
    u_old = dino_old['u'].isel(time=idx_old, level=k_old).mean('lon').compute().values
    lat_old = dino_old.lat.values

    t_low = dino_low['temperature'].isel(time=idx_low, level=k_low).mean('lon').compute().values
    u_low = dino_low['u'].isel(time=idx_low, level=k_low).mean('lon').compute().values
    lat_low = dino_low.lat.values

    t_isca = isca_ds['temp'].isel(time=idx_isca, pfull=k_isca).mean('lon').compute().values
    u_isca = isca_ds['ucomp'].isel(time=idx_isca, pfull=k_isca).mean('lon').compute().values
    lat_isca = isca_ds.lat.values

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for lat, t, u, style, label in [
        (lat_old, t_old, u_old, dict(color='C0', ls='-'), f'dinosaur, old top'),
        (lat_low, t_low, u_low, dict(color='C0', ls='--'), f'dinosaur, low top'),
        (lat_isca, t_isca, u_isca, dict(color='C1', ls='-'), f'Isca'),
    ]:
        axes[0].plot(lat, t, label=label, **style)
        axes[1].plot(lat, u, label=label, **style)
    axes[0].set_xlabel('latitude [deg]'); axes[0].set_ylabel('T [K]')
    axes[0].set_title(f'Zonal-mean T at 1 bar, {title_suffix}')
    axes[0].legend(fontsize=9)
    axes[1].set_xlabel('latitude [deg]'); axes[1].set_ylabel('u [m/s]')
    axes[1].set_title(f'Zonal-mean u at 1 bar, {title_suffix}')
    axes[1].legend(fontsize=9)
    plt.tight_layout()
    plt.show()

plot_1bar_t_u_threeway(t170_modeA, t170_modeA_lowtop, isca_t170_modeA,
                        p_bar_t170a, p_bar_lowtop, isca_p_bar,
                        day_old=300, day_low=300, day_isca=300,
                        title_suffix='mode A, day ~300')
""")

md(r"""
**Not yet interpreted in detail here** -- run and inspect the actual
plotted curves before drawing conclusions; consistent with section 20's
finding (all three panels visually similar there), the expectation is
close agreement here too, but confirm rather than assume.
""")

md(r"""
### 20c. Mode C: does the low top resolve the large ($\sim$800x) gap?

The real test, per Stephen's request. `lian_showman_modeC_t170_lowtop_1000day`
launched fresh once the GPU was free; compared here at day $\sim$300
(matching Isca's cap and section 20's own convention) once that run
reached a usable day count, rather than waiting for the full 1000 days.
""")

code(r"""
t170_modeC_lowtop = load_run('lian_showman_modeC_t170_lowtop_1000day')
print('grid:', t170_modeC_lowtop.sizes['lon'], 'x', t170_modeC_lowtop.sizes['lat'],
      'x', t170_modeC_lowtop.sizes['level'], 'levels, up to day',
      float(t170_modeC_lowtop.time.values[-1]))

d_idx_300c_lowtop = int(np.argmin(np.abs(t170_modeC_lowtop.time.values - 300)))
sigma_lowtop_c = t170_modeC_lowtop.level.values
lat_lowtop_c = t170_modeC_lowtop.lat.values
ps_lowtop_c = float(t170_modeC_lowtop['surface_pressure'].mean())
p_bar_lowtop_c = sigma_lowtop_c * ps_lowtop_c / 1e5
u_lowtop_300c = t170_modeC_lowtop['u'].isel(time=d_idx_300c_lowtop).mean('lon').compute().values

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
vmax = max(np.abs(d_u_300c).max(), np.abs(i_u_300c).max(), np.abs(u_lowtop_300c).max(), 1.0)

panels_c = [
    (axes[0], lat_t170c, p_bar_t170c, d_u_300c, f'dinosaur, old top, day {int(t170_modeC.time.values[d_idx_300c])}'),
    (axes[1], lat_lowtop_c, p_bar_lowtop_c, u_lowtop_300c, f'dinosaur, low top, day {int(t170_modeC_lowtop.time.values[d_idx_300c_lowtop])}'),
    (axes[2], isca_lat_c, isca_p_bar_c, i_u_300c, f'Isca, day {int(isca_t170_modeC.time.values[i_idx_300c])}'),
]
for ax, lat, p_bar, u, title in panels_c:
    pcm = ax.pcolormesh(lat, p_bar, u, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
    ax.set_yscale('log')
    ax.axhline(10, color='k', linestyle='--', lw=1)
    ax.set_title(title)
    ax.set_xlabel('latitude [deg]')
axes[0].set_ylabel('pressure [bar]')
axes[0].invert_yaxis()
fig.colorbar(pcm, ax=axes, shrink=0.85, label='u [m/s]')
fig.suptitle('T170, mode C, day ~300: dinosaur (old/low top) vs. Isca zonal-mean u', y=1.03)
plt.show()

stats_lowtop_c = eddy_stats_at_1bar(t170_modeC_lowtop.isel(time=slice(0, d_idx_300c_lowtop + 1)), p_bar_lowtop_c)
u_lt_c, v_lt_c = t170_modeC_lowtop['u'].isel(time=d_idx_300c_lowtop), t170_modeC_lowtop['v'].isel(time=d_idx_300c_lowtop)
u_bar_lt_c, v_bar_lt_c = u_lt_c.mean('lon'), v_lt_c.mean('lon')
zke_lt_c = float((0.5 * (u_bar_lt_c**2 + v_bar_lt_c**2)).sum().compute())
eke_lt_c = float((0.5 * ((u_lt_c - u_bar_lt_c)**2 + (v_lt_c - v_bar_lt_c)**2)).mean('lon').sum().compute())
eddy_frac_lowtop_300c = eke_lt_c / (zke_lt_c + eke_lt_c)

d_u_last_c, d_v_last_c = t170_modeC['u'].isel(time=d_idx_300c), t170_modeC['v'].isel(time=d_idx_300c)
d_u_bar_300c, d_v_bar_300c = d_u_last_c.mean('lon'), d_v_last_c.mean('lon')
d_zke_300c = float((0.5 * (d_u_bar_300c**2 + d_v_bar_300c**2)).sum().compute())
d_eke_300c = float((0.5 * ((d_u_last_c - d_u_bar_300c)**2 + (d_v_last_c - d_v_bar_300c)**2)).mean('lon').sum().compute())
eddy_frac_old_300c = d_eke_300c / (d_zke_300c + d_eke_300c)

i_u_last_c, i_v_last_c = isca_t170_modeC['ucomp'].isel(time=i_idx_300c), isca_t170_modeC['vcomp'].isel(time=i_idx_300c)
i_u_bar_300c, i_v_bar_300c = i_u_last_c.mean('lon'), i_v_last_c.mean('lon')
i_zke_300c = float((0.5 * (i_u_bar_300c**2 + i_v_bar_300c**2)).sum().compute())
i_eke_300c = float((0.5 * ((i_u_last_c - i_u_bar_300c)**2 + (i_v_last_c - i_v_bar_300c)**2)).mean('lon').sum().compute())
eddy_frac_isca_300c = i_eke_300c / (i_zke_300c + i_eke_300c)

print(f'day-300 eddy KE fraction -- dinosaur old top: {eddy_frac_old_300c:.6f}, '
      f'dinosaur low top: {eddy_frac_lowtop_300c:.6f}, Isca: {eddy_frac_isca_300c:.6f}')
print(f'ratio to Isca -- old top: {eddy_frac_old_300c/eddy_frac_isca_300c:.1f}x, '
      f'low top: {eddy_frac_lowtop_300c/eddy_frac_isca_300c:.1f}x')
""")

code(r"""
plot_1bar_t_u_threeway(t170_modeC, t170_modeC_lowtop, isca_t170_modeC,
                        p_bar_t170c, p_bar_lowtop_c, isca_p_bar_c,
                        day_old=300, day_low=300, day_isca=300,
                        title_suffix='mode C, day ~300')
""")

md(r"""
**A genuinely nuanced answer -- not a clean "yes" or "no."** The two
diagnostics tell complementary, not contradictory, stories:

- **Day-300 eddy KE fraction**: old top is 42.3x Isca's level (not
  quite section 16's later-reported $\sim$800x -- that comparison was at
  a different, presumably later day; eddy activity keeps growing with
  time in this run, so a smaller gap this early is expected). Low top is
  **0.2x** Isca's level -- *under*-active, not over-active. The low top
  doesn't converge dinosaur onto Isca's eddy-activity level; it overshoots
  past it to the other side, from 42x too active to noticeably too quiet.
- **Zonal-mean structure at 1 bar** (the direct field comparison) tells a
  different, much more encouraging story: `dinosaur`'s old-top run has a
  spurious, sharp equatorial jet spike (+10 m/s) at 1 bar that is
  completely absent from *both* the low-top run and Isca -- with the low
  top applied, `dinosaur`'s zonal-mean $u$ at 1 bar tracks Isca's almost
  exactly. Temperature also moves measurably closer to Isca, consistent
  with mode A's own 1-bar finding.

**Reading at day 300 alone**: the low top removes a real, specific artifact
(the spurious equatorial jet spike) and the day-300 eddy fraction looks
*quieter* than Isca's rather than matched to it. But this snapshot turns
out to be misleading about the longer-run picture -- see below.
""")

md(r"""
### 20d. The full 1000-day picture: delayed onset, not suppression

The low-top run has now finished its full 1000 days (it was still running
when 20c was first written). The eddy-KE-fraction *trajectory*, not just
the day-300 snapshot, tells a materially different story.
""")

code(r"""
def eddy_frac_trajectory(ds):
    u, v = ds['u'], ds['v']
    u_bar, v_bar = u.mean('lon'), v.mean('lon')
    zke = (0.5 * (u_bar**2 + v_bar**2)).sum(['level', 'lat']).compute()
    eke = (0.5 * ((u - u_bar)**2 + (v - v_bar)**2)).mean('lon').sum(['level', 'lat']).compute()
    return (eke / (zke + eke)).values

f_old_traj = eddy_frac_trajectory(t170_modeC)
f_low_traj = eddy_frac_trajectory(t170_modeC_lowtop)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(t170_modeC.time.values, f_old_traj, label='dinosaur, old top')
ax.plot(t170_modeC_lowtop.time.values, f_low_traj, label='dinosaur, low top')
ax.axhline(eddy_frac_isca_300c, color='C2', ls='--', label='Isca (day 300, last available)')
ax.set_yscale('log')
ax.set_xlabel('day'); ax.set_ylabel('eddy KE fraction')
ax.legend()
ax.set_title('Mode C: eddy KE fraction over the full 1000-day run')
plt.tight_layout()
plt.show()

print(f'low top: minimum={f_low_traj.min():.2e} (day {t170_modeC_lowtop.time.values[f_low_traj.argmin()]:.0f}), '
      f'peak={f_low_traj.max():.2e} (day {t170_modeC_lowtop.time.values[f_low_traj.argmax()]:.0f}), '
      f'day-1000 value={f_low_traj[-1]:.2e} ({f_low_traj[-1]/eddy_frac_isca_300c:.1f}x Isca day-300 reference)')
""")

md(r"""
**Not suppression -- a substantially delayed onset.** Low top's eddy
fraction actually *decreases* from its day-50 starting point through
roughly day 250, dipping below Isca's day-300 reference (this is what the
day-300 snapshot in 20c caught -- a real but temporary minimum, not a
stable quiet state). It then rises steadily from $\sim$day 450 onward,
crosses back above the Isca reference around day 500-550, peaks around day
750, and partially relaxes to settle by day 1000 at roughly 15-20x the
Isca day-300 reference level -- still elevated, but a very different,
much smaller gap than old top's $\sim$300x at the same day. Old top's own
onset happens far earlier (steeply rising from $\sim$day 200-300, matching
the original mode C finding) and plateaus around $\sim$day 500 at a
consistently higher level throughout.

**Revised conclusion**: the lower model top does not prevent `dinosaur`'s
mode C from developing eddy activity that Isca's own run never shows (at
least not through day 300, the only window Isca data covers) -- it delays
that onset by roughly 400-500 days and reduces its ultimate magnitude by
roughly an order of magnitude, but the qualitative disagreement with Isca
persists at long run length either way. This is a real, substantial,
partial mitigation -- not the root-cause fix Stephen's original question
was testing for. Whatever makes `dinosaur`'s mode C destabilize when
Isca's doesn't is a genuine dynamical difference between the codebases at
this resolution/forcing combination, not primarily a vertical-grid
artifact -- the low top changes the timing and strength of that
destabilization without preventing it.
""")

md(r"""
## 21. Mode B: does the low top change the dinosaur-vs-Isca picture?

Completing the same three-way comparison already done for modes A and C
(sections 20/20c), now that `lian_showman_modeB_t170_lowtop_1000day` has
finished its full 1000 days.
""")

code(r"""
t170_modeB_lowtop = load_run('lian_showman_modeB_t170_lowtop_1000day')
print('grid:', t170_modeB_lowtop.sizes['lon'], 'x', t170_modeB_lowtop.sizes['lat'],
      'x', t170_modeB_lowtop.sizes['level'], 'levels, up to day',
      float(t170_modeB_lowtop.time.values[-1]))

d_idx_300b_lowtop = int(np.argmin(np.abs(t170_modeB_lowtop.time.values - 300)))
sigma_lowtop_b = t170_modeB_lowtop.level.values
lat_lowtop_b = t170_modeB_lowtop.lat.values
ps_lowtop_b = float(t170_modeB_lowtop['surface_pressure'].mean())
p_bar_lowtop_b = sigma_lowtop_b * ps_lowtop_b / 1e5
u_lowtop_300b = t170_modeB_lowtop['u'].isel(time=d_idx_300b_lowtop).mean('lon').compute().values

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
vmax = max(np.abs(d_u_300b).max(), np.abs(i_u_300b).max(), np.abs(u_lowtop_300b).max(), 1.0)

panels_b = [
    (axes[0], lat_t170b, p_bar_t170b, d_u_300b, f'dinosaur, old top, day {int(t170_modeB.time.values[d_idx_300b])}'),
    (axes[1], lat_lowtop_b, p_bar_lowtop_b, u_lowtop_300b, f'dinosaur, low top, day {int(t170_modeB_lowtop.time.values[d_idx_300b_lowtop])}'),
    (axes[2], isca_lat_b, isca_p_bar_b, i_u_300b, f'Isca, day {int(isca_t170_modeB.time.values[i_idx_300b])}'),
]
for ax, lat, p_bar, u, title in panels_b:
    pcm = ax.pcolormesh(lat, p_bar, u, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
    ax.set_yscale('log')
    ax.axhline(10, color='k', linestyle='--', lw=1)
    ax.set_title(title)
    ax.set_xlabel('latitude [deg]')
axes[0].set_ylabel('pressure [bar]')
axes[0].invert_yaxis()
fig.colorbar(pcm, ax=axes, shrink=0.85, label='u [m/s]')
fig.suptitle('T170, mode B, day ~300: dinosaur (old/low top) vs. Isca zonal-mean u', y=1.03)
plt.show()

def eddy_frac_at_day(ds, day):
    idx = int(np.argmin(np.abs(ds.time.values - day)))
    u, v = ds['u'].isel(time=idx), ds['v'].isel(time=idx)
    u_bar, v_bar = u.mean('lon'), v.mean('lon')
    zke = float((0.5 * (u_bar**2 + v_bar**2)).sum().compute())
    eke = float((0.5 * ((u - u_bar)**2 + (v - v_bar)**2)).mean('lon').sum().compute())
    return eke / (zke + eke)

def eddy_frac_at_day_isca(ds, day, u_name='ucomp', v_name='vcomp'):
    idx = int(np.argmin(np.abs(ds.time.values - day)))
    u, v = ds[u_name].isel(time=idx), ds[v_name].isel(time=idx)
    u_bar, v_bar = u.mean('lon'), v.mean('lon')
    zke = float((0.5 * (u_bar**2 + v_bar**2)).sum().compute())
    eke = float((0.5 * ((u - u_bar)**2 + (v - v_bar)**2)).mean('lon').sum().compute())
    return eke / (zke + eke)

eddy_frac_old_300b = eddy_frac_at_day(t170_modeB, 300)
eddy_frac_lowtop_300b = eddy_frac_at_day(t170_modeB_lowtop, 300)
eddy_frac_isca_300b = eddy_frac_at_day_isca(isca_t170_modeB, 300)
print(f'day-300 eddy KE fraction -- dinosaur old top: {eddy_frac_old_300b:.6f}, '
      f'dinosaur low top: {eddy_frac_lowtop_300b:.6f}, Isca: {eddy_frac_isca_300b:.6f}')
print(f'ratio to Isca -- old top: {eddy_frac_old_300b/eddy_frac_isca_300b:.2f}x, '
      f'low top: {eddy_frac_lowtop_300b/eddy_frac_isca_300b:.2f}x')
""")

code(r"""
plot_1bar_t_u_threeway(t170_modeB, t170_modeB_lowtop, isca_t170_modeB,
                        p_bar_t170b, p_bar_lowtop_b, isca_p_bar_b,
                        day_old=300, day_low=300, day_isca=300,
                        title_suffix='mode B, day ~300')
""")

md(r"""
### 21b. Mode B eddy KE fraction over the full 1000-day run

Mirroring section 20d's trajectory view for mode C -- checking whether a
day-300 snapshot alone would be misleading here too before drawing any
conclusion.
""")

code(r"""
f_old_traj_b = eddy_frac_trajectory(t170_modeB)
f_low_traj_b = eddy_frac_trajectory(t170_modeB_lowtop)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(t170_modeB.time.values, f_old_traj_b, label='dinosaur, old top')
ax.plot(t170_modeB_lowtop.time.values, f_low_traj_b, label='dinosaur, low top')
ax.axhline(eddy_frac_isca_300b, color='C2', ls='--', label='Isca (day 300, last available)')
ax.set_yscale('log')
ax.set_xlabel('day'); ax.set_ylabel('eddy KE fraction')
ax.legend()
ax.set_title('Mode B: eddy KE fraction over the full 1000-day run')
plt.tight_layout()
plt.show()

print(f'old top:  final={f_old_traj_b[-1]:.2e} ({f_old_traj_b[-1]/eddy_frac_isca_300b:.2f}x Isca day-300 reference)')
print(f'low top:  final={f_low_traj_b[-1]:.2e} ({f_low_traj_b[-1]/eddy_frac_isca_300b:.2f}x Isca day-300 reference)')
""")

md(r"""
**Mode B: the low top helps the wind field a lot, but doesn't close the
eddy-activity gap.** Two diagnostics, genuinely telling different parts of
the story rather than disagreeing:

- **Zonal-mean u at 1 bar** (the direct, physically central comparison for
  Mode B's signature equatorial superrotating jet): the low-top run tracks
  Isca's curve almost exactly, including the mid-latitude wave structure
  where the old-top run visibly diverges -- a genuine, clean improvement,
  matching the pattern already seen in modes A and C.
- **Zonal-mean T at 1 bar**: all three share the same wavenumber-6 pattern,
  but with a systematic offset -- Isca warmest, old top coldest, low top
  roughly halfway between. The low top narrows this gap but doesn't close
  it.
- **Eddy KE fraction**: unlike modes A/C, *neither* model-top choice gets
  close to Isca's single day-300 reference point here -- both old and low
  top stay a factor of a few *below* it for the entire 1000-day run (day
  -300 ratios 0.20x/0.48x; by day 1000, 0.33x/0.11x -- the two trajectories
  cross more than once, so which one is "closer" depends on when you look,
  another instance of why the full trajectory matters more than a single
  snapshot). Isca only has the one reference day here, so this can't be
  extended into a fair trajectory-vs-trajectory comparison the way the
  dinosaur old-vs-low-top comparison can.

**Summary across all three Lian-Showman modes (Stephen's "great result" --
the dycore itself behaves)**: mode A was already close and stays close
regardless of model top (section 20). Mode C's large gap is a delayed
-onset instability that the low top mitigates (smaller, later) but does
not remove (section 20d). Mode B's core wind-field signature matches
Isca closely with the low top; its eddy-activity level runs persistently
quieter than Isca's single reference point regardless of model top, a
different and less conclusively-resolved kind of gap than mode C's since
there's no Isca trajectory to compare against. With all three dry
-dynamics modes now checked at T170 against Isca, this closes out the
Lian-Showman validation thread; the open, actively-worked question is the
grey-radiation configuration instead (see `grey_radiation_results_log
.ipynb` and the column-model/spectral-filter investigation in
`column_model_results_log.ipynb`).
""")

nb['cells'] = cells

with open('notebooks/jupiter/results_log.ipynb', 'w') as f:
    nbf.write(nb, f)

print('wrote notebooks/jupiter/results_log.ipynb with', len(cells), 'cells')
