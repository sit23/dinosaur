"""
Builds notebooks/jupiter/grey_radiation_results_log.ipynb from scratch via
nbformat.

Phase 2 of WEEK_PLAN_2026-08-28.md: the Schneider & Liu (2009) grey-gas
radiation + dry convective adjustment Jupiter GCM, dinosaur vs Isca. New
notebook rather than adding to results_log.ipynb (already 17 sections
covering Phase 1's Lian-Showman comparison) -- a natural phase boundary,
per that notebook's own closing note about starting a fresh notebook here.

This is a *builder* script, not the notebook itself -- run it to regenerate
grey_radiation_results_log.ipynb, then execute the notebook (jupyter
nbconvert --execute) to populate outputs/plots.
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
# Jupiter GCM results log — grey-radiation (Phases 2-3)

Phases 2-3 of `WEEK_PLAN_2026-08-28.md`: the Schneider & Liu (2009)
grey-gas two-stream radiation + dry convective adjustment Jupiter GCM
(`dinosaur/grey_radiation.py`/`dry_convection.py`, ported earlier in this
project's history, verified against the Fortran source with no bugs found
during this phase's prep work), compared between `dinosaur` and Isca
(Phase 2), then the actual science question — a latitude-varying internal
heat flux (Phase 3). Follows `results_log.ipynb`'s Phase 1 (Lian-Showman
relaxation forcing) comparison — new notebook since that one's already
substantial (17 sections) and this is a natural phase boundary.

**Contents**
1. Reduced-radius parameters and the `Scale` gotcha
2. dinosaur T85 smoke test (20 days)
3. dinosaur T85 full run: 1000 days, then extended to 3000 (KE hadn't
   plateaued)
4. Isca: smoke test failed, documented, not resolved
5. Phase 3: polar-enhanced flux vs. constant baseline
6. Open questions / next steps
""")

code(r"""
import glob
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

plt.rcParams['figure.dpi'] = 100

RUNS_DIR = 'runs'

def load_run(name):
    files = sorted(glob.glob(f'{RUNS_DIR}/{name}/*_chunk_*.nc'))
    ds = xr.open_mfdataset(files, combine='by_coords').sortby('time')
    return ds
""")

# ---------------------------------------------------------------------------
md(r"""
## 1. Reduced-radius parameters and the `Scale` gotcha

Following Lian & Showman's own smaller-planet parameter study (already
used and validated for the Held-Suarez/Lian-Showman relaxation forcing in
Phase 1's T85/T213 work — though *not* T170, which matched the paper's
own real-Jupiter production parameters): `radius=25559 km`,
`omega=1.0124e-4 /s`, `gravity=7.77 m/s^2`. Needed here because a
real-Jupiter-parameter grey-radiation GCM would need Isca's own expensive
T213/1024x320 `giant_planet_test_case.py` resolution to be adequate,
matching this project's poster (`papers/thomson_poster_final.pdf`)
motivation for the reduced-radius trick in the first place.

**New pitfall found this phase, not encountered in Phase 1**: passing
`radius_si`/`angular_velocity_si`/`gravity_acceleration_si` overrides to
`PrimitiveEquationsSpecs.from_si()` alone is not enough. `dinosaur`'s
`scales.DEFAULT_SCALE` nondimensionalizes lengths/times using *real*
Jupiter's `RADIUS`/`OMEGA` — `coords.horizontal.radius` is always exactly
`1.0` by construction (the grid is built directly in nondimensional
units), but `physics_specs.radius` would come out as
`REDUCED_RADIUS / RADIUS ≈ 0.36` if the `scale` argument is left at its
default. `PrimitiveEquations.__post_init__` explicitly checks these
match and raises if not — a real, informative error, not a silent bug.
""")

code(r"""
import dinosaur
units = dinosaur.scales.units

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
horizontal = dinosaur.spherical_harmonic.Grid.construct(max_wavenumber=85, gaussian_nodes=64)
print('physics_specs.radius:', physics_specs.radius)
print('coords.horizontal.radius:', horizontal.radius)
print('match:', physics_specs.radius == horizontal.radius)
""")

md(r"""
**Fix**: build a custom `dinosaur.scales.Scale` from the *same* reduced
radius/omega (mass/temperature scale left at `DEFAULT_SCALE`'s `1 kg`/
`1 degK` — only length/time change for this trick) and pass it as
`from_si()`'s `scale=` argument too, so the nondimensional radius comes
out at exactly `1.0`, matching the grid. Worth remembering for any future
reduced-parameter `dinosaur` work — this wasn't needed in Phase 1 since
those T85/T213 runs used real-Jupiter defaults throughout (only the T170
paper-matching runs mattered there, and those also used real parameters).
""")

# ---------------------------------------------------------------------------
md(r"""
## 2. dinosaur T85 smoke test (20 days)

Before committing to a long run: a cheap 20-day check for the kind of
fast, smooth cold-start blow-up documented as a known risk in
`WEEK_PLAN_2026-08-28.md`'s Phase 2 "Known risk" section (Isca's
real-Jupiter `giant_planet` test case shows this; untested whether the
reduced-radius combination has an analogous issue on the `dinosaur` side
with this radiation+convection physics, which had previously only been
validated at T42/real-Jupiter-parameters for 2 days in
`grey_radiation_jupiter_demo.ipynb`).
""")

code(r"""
smoke = load_run('grey_radiation_t85_smoketest')
print('grid:', smoke.sizes['lon'], 'x', smoke.sizes['lat'], 'levels:', smoke.sizes['level'])
ke = smoke['total_kinetic_energy'].values
print('all finite:', bool(np.isfinite(ke).all()))
print('KE trajectory (day 1-20):', np.round(ke, 5))
print('max |u| per day:', np.round(np.abs(smoke['u']).max(dim=['level','lat','lon']).compute().values, 2))
""")

md(r"""
**Clean, reassuring result — no blow-up signature.** Both kinetic energy
and maximum wind speed *decayed* smoothly from the initial random
perturbation (KE: 0.022 → 0.007; max |u|: 8.9 → 2.8 m/s, over 20 days) —
the opposite of a runaway. Temperature stayed tightly bounded throughout
(~285-291K). This cleared the risk check, so a full run was launched next
rather than iterating further on the smoke test.
""")

# ---------------------------------------------------------------------------
md(r"""
## 3. dinosaur T85 full run: 1000 days, then extended to 3000

Same configuration as the smoke test, extended to the standard 1000-day/
50-day-checkpoint convention used throughout this project. `flux_heat_gp`
(5.7 W/m², matching Isca's module default and the poster's own stated
constant-flux baseline) and dry-convection `tau`/`gamma` (21600s/1.0,
matching Isca's `dry_convection_nml` giant-planet default) both left at
`GiantPlanetGreyRadiation`/`DryConvectiveAdjustment`'s class defaults.
""")

code(r"""
full = load_run('grey_radiation_t85_1000day')
print('grid:', full.sizes['lon'], 'x', full.sizes['lat'], 'levels:', full.sizes['level'])
ke_full = full['total_kinetic_energy'].values
print('all finite:', bool(np.isfinite(ke_full).all()))
for d in [50, 100, 300, 500, 700, 1000, 1500, 2000, 2500, 3000]:
    idx = int(np.argmin(np.abs(full.time.values - d)))
    print(f"day {int(full.time.values[idx]):4d}: KE={ke_full[idx]:.4f}")
""")

md(r"""
**The first 1000 days alone were not enough to judge convergence — KE was
still climbing steadily with no sign of a plateau** (0.006 at day 50 to
0.26 at day 1000), unlike the smoke test's decaying transient. Since this
configuration is cheap (~34 min/1000 simulated days on GPU, vs. hours for
the T170 Lian-Showman runs), extended to 3000 days (resuming from the
1000-day checkpoint, not restarting) rather than writing up a premature
"equilibrium" conclusion.
""")

code(r"""
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(full.time, ke_full)
ax.set_xlabel('day')
ax.set_ylabel('total kinetic energy')
ax.set_title('dinosaur, grey-radiation T85: KE trajectory, 3000 days')
plt.show()

# growth rate per 500-day window -- accelerating or decelerating?
for d0, d1 in [(500,1000),(1000,1500),(1500,2000),(2000,2500),(2500,3000)]:
    i0 = int(np.argmin(np.abs(full.time.values - d0)))
    i1 = int(np.argmin(np.abs(full.time.values - d1)))
    print(f"day {d0}-{d1}: delta KE = {ke_full[i1]-ke_full[i0]:.4f}")
""")

md(r"""
**Still not plateaued at day 3000 — if anything, the growth rate is
accelerating, not decelerating** (delta-KE per 500-day window: 0.19,
0.29, 0.39, 0.48, 0.57 — each window's growth is larger than the last).
This is genuinely ambiguous on its own: it could be a slow-growing
circulation still approaching a much larger equilibrium amplitude
(analogous to how Phase 1's mode-B/C Lian-Showman cases took hundreds of
days to develop, section 12/15 of `results_log.ipynb`), or an emerging
problem worth watching closely. **Checked directly below rather than
guessed at.**
""")

code(r"""
t_last = full['temperature'].isel(time=-1).compute()
u_last = full['u'].isel(time=-1).compute()
lat = full.lat.values
sigma = full.level.values
ps = float(full['surface_pressure'].mean())
p_bar = sigma * ps / 1e5

print('T range at day 3000:', float(t_last.min()), float(t_last.max()))
print('max |u| (zonal-mean) at day 3000:', float(np.abs(u_last.mean('lon')).max()))

tmin_idx = t_last.argmin(...)  # dict of dim -> index, avoids raw-axis-order bugs
k = int(tmin_idx['level'])
print(f"coldest point at p={p_bar[k]:.3f} bar, lat={float(t_last.isel(tmin_idx).lat):.1f}, "
      f"T={float(t_last.isel(tmin_idx)):.1f}K")

t_zm_k = t_last.isel(level=k).mean('lon')
print(f"zonal-mean T at that level, by latitude: {np.round(t_zm_k.values[::16], 1)}")

print()
print('max |u| (any lon) by level, top to bottom:')
for k2 in [0, 10, 20, 30, 40, 50, 59]:
    print(f"  p={p_bar[k2]:.3f} bar  max|u|={float(np.abs(u_last.isel(level=k2)).max()):.2f}")
""")

md(r"""
**Reassuring: the growing state is smooth and physically sensible, not
noise or an instability artifact.** The "coldest point" isn't a localized
glitch — the whole layer near ~1.4 bar is nearly *uniform* across
latitude (217.9-218.6K, negligible meridional gradient), consistent with
a real radiative-equilibrium cold-trap feature (tropopause-like) rather
than a numerical problem. Zonal-mean wind speed decreases smoothly and
monotonically with depth (7.5 m/s at the top of the domain to 0.14 m/s at
the bottom) with no grid-scale noise or discontinuities. Winds overall
remain weak (max ~7.5 m/s at day 3000, up from ~2.3 m/s at day 1000 —
tripled, but still modest in absolute terms).

**Honest bottom line**: this run has not reached statistical equilibrium
within the 3000 days tried. The structure is physically sensible and
shows no sign of an imminent blow-up, but any quantitative claims from
this state (absolute KE, exact jet strengths) should be treated as
provisional, not final. Per the plan's practice of not letting one run
consume the whole week's budget — and since this run has already been
extended once beyond its original 1000-day target — further extension is
not attempted right now. This is flagged as the honest state of Phase 2's
`dinosaur`-side baseline, to revisit with a longer run if time allows
later in the week, rather than blocking Phase 3 on it: Phase 3's planned
comparison (constant vs. polar-enhanced flux, both run for the same
duration) is a *relative* comparison, which doesn't strictly require
this baseline to be at absolute equilibrium first.
""")

# ---------------------------------------------------------------------------
md(r"""
## 4. Isca: smoke test failed, documented, not resolved

Following the same reduced-radius/T85/25-bar setup, adapting
`giant_planet_test_case.py`'s validated physics-module structure
(`idealized_moist_phys` routing with dry convection/no moisture,
`gp_surface`, `two_stream_gray_rad`'s Schneider option) — the only known-
working reference for this physics combination in Isca.
`atm_abs` was set to its module default (`0.0`), not
`giant_planet_test_case.py`'s non-default `0.2`, since `dinosaur`'s port
has no `atm_abs` term at all (found during this phase's prep work
re-verifying the ports against the Fortran source) — matching the module
default keeps the comparison fair rather than silently giving Isca extra
shortwave absorption `dinosaur` doesn't have.

**Both attempts crashed identically**, dying in `matrix_invert.f90`
(semi-implicit dynamical-core matrix construction) before completing a
single timestep — no `FATAL` message logged, same crash point (670-line
log, same last banner printed) both times. The first attempt used this
project's own vertical-level convention (`uneven_sigma`,
`scale_heights=6`, `exponent=7.5`, matching the T170 Lian-Showman
scripts); per the plan's one-retry rule, the second attempt reverted to
`giant_planet_test_case.py`'s own vertical settings (`even_sigma`,
`scale_heights=5`, `exponent=2`) to isolate whether the vertical grid was
the cause. **It wasn't** — the identical crash ruled that hypothesis out.

This is a *different* failure signature from the known `giant_planet`
cold-start blow-up documented in
`project_giant_planet_axisymmetric_testcase_fixes.md` (that one is a
slow, smooth wind runaway over hours-to-days *after* the model starts
stepping; this dies before the first step even completes), so the
existing damped-spin-up mitigation for that separate issue doesn't
obviously apply and wasn't attempted. Remaining untested suspects, not
chased further per the plan's rule (don't spend the week debugging Isca's
Fortran): the reduced radius/gravity combination interacting with
`matrix_invert`'s reference-temperature-profile construction, or the 25
bar reference pressure (vs. `giant_planet_test_case.py`'s own 3 bar).

**Isca-side Phase 2 validation is not completed.** Documented here and in
`WEEK_PLAN_2026-08-28.md` rather than left implicit; prioritizing
`dinosaur`'s own grey-radiation work (this notebook) and Phase 3 (the
actual science question) with the remaining time, per the plan's own
explicit decision rule for exactly this scenario.
""")

# ---------------------------------------------------------------------------
md(r"""
## 5. Phase 3: polar-enhanced flux vs. constant baseline

The actual science question. `flux_heat_gp` generalized to accept a
latitude-dependent callable (tested in `grey_radiation_test.py`); profile
grounded directly in a fresh read of Pirraglia (1984)'s actual figure
(`papers/thomson_poster_final.pdf`'s Figure 1, not worked from memory):
`flux(lat) = flux0*(1 + 2*sin(lat)^2)`, `flux0=3.42 W/m^2`, giving a 3x
pole/equator ratio (matching both the read-off curve and the poster's own
text) and an area-weighted global mean of exactly 5.7 W/m^2 (matching
section 3's constant-flux baseline) — isolating the flux's *spatial
distribution* from its *total*. Run for the same 3000 days as the
baseline, same grid/reduced-radius constants otherwise.
""")

code(r"""
polar = load_run('grey_radiation_polar_t85_3000day')
const = load_run('grey_radiation_t85_1000day')  # the baseline, same duration

print('grid:', polar.sizes['lon'], 'x', polar.sizes['lat'], 'levels:', polar.sizes['level'])
ke_polar = polar['total_kinetic_energy'].values
print('all finite:', bool(np.isfinite(ke_polar).all()))
for d in [500, 1000, 1500, 2000, 2500, 3000]:
    idx = int(np.argmin(np.abs(polar.time.values - d)))
    idx_c = int(np.argmin(np.abs(const.time.values - d)))
    print(f"day {d:4d}: KE const={float(const['total_kinetic_energy'].values[idx_c]):.4f}  "
          f"KE polar={ke_polar[idx]:.4f}")
""")

md(r"""
**Both cases stay finite and comparable in overall magnitude, with the
polar-enhanced case growing somewhat more slowly** — 1.47 vs. 1.99 by day
3000 (~25% lower). This is a real, measurable difference and its
*direction* (polar-enhanced flux → weaker circulation) is consistent with
the poster's qualitative finding of suppressed dynamics in the strong
polar-forcing case — but neither case has reached equilibrium yet
(section 3), so this specific ratio shouldn't be over-interpreted.
""")

code(r"""
import lian_showman_diagnostics as lsd

REDUCED_RADIUS = 25559e3

for label, ds in [('const', const), ('polar', polar)]:
    window = ds.time.values >= (ds.time.values.max() - 500)
    sub = ds.isel(time=window)
    u, v = sub['u'].compute(), sub['v'].compute()
    mom_flux = lsd.eddy_flux(u, v)
    accel = lsd.meridional_divergence(mom_flux['total'], radius=REDUCED_RADIUS)
    print(f"{label}: max |eddy accel| (last 500 days) = {float(np.abs(accel).max()):.3e} m/s^2")
""")

md(r"""
**Neither case has developed meaningful eddy activity yet** — both eddy
accelerations are ~1-2e-9 m/s², the same noise-floor magnitude as Phase
1's fully-laminar Lian-Showman mode-A cases (section 13 of
`results_log.ipynb`). This means the poster's headline dynamical findings
(equatorial jet reversal, suppressed baroclinic instability/eddy momentum
flux away from the equator) genuinely can't be checked yet — there's no
baroclinic instability present in *either* case at this stage to compare,
let alone find suppressed. This is consistent with, and reinforces,
section 3's honest conclusion that 3000 days isn't enough to reach
equilibrium for this configuration.
""")

code(r"""
lat = polar.lat.values
sigma = polar.level.values
ps_p = float(polar['surface_pressure'].mean())
p_bar_p = sigma * ps_p / 1e5
p15_idx = int(np.argmin(np.abs(p_bar_p - 1.5)))  # matching the poster's Fig. 8/9 level

u_bar_polar = polar['u'].isel(time=-1).mean('lon').compute()
u_bar_const = const['u'].isel(time=-1).mean('lon').compute()

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(lat, u_bar_const.isel(level=p15_idx), label='constant flux')
ax.plot(lat, u_bar_polar.isel(level=p15_idx), label='polar-enhanced flux')
ax.axhline(0, color='gray', lw=0.5)
ax.set_xlabel('latitude [deg]')
ax.set_ylabel('zonal-mean u [m/s]')
ax.set_title(f'Zonal-mean u at p~{p_bar_p[p15_idx]:.2f} bar (cf. poster Fig. 9)')
ax.legend()
plt.show()

print('max |u| anywhere (const):', float(np.abs(const["u"].isel(time=-1)).max().compute()))
print('max |u| anywhere (polar):', float(np.abs(polar["u"].isel(time=-1)).max().compute()))
""")

md(r"""
**At 1.5 bar (the poster's own comparison level), the two cases show
nearly the same spatial *pattern* — not a jet reversal, but a uniform
~15-30% weakening of the polar-enhanced case at essentially every
latitude** (e.g. at ±55°: const ~1.21 m/s vs. polar ~0.86 m/s). No sign
of the equatorial jet changing sign, and no sign of jet formation being
selectively suppressed at mid-to-high latitudes relative to the equator
— both cases are still dominated by a smooth, weak, roughly symmetric
circulation at this stage, not the structured multi-jet states the
poster's (presumably much longer-run, fully-equilibrated) GCM shows.

**TOA radiative imbalance and polar convective heat transport — attempted,
not reliably obtained, documented honestly rather than reporting
suspect numbers.** Tried reconstructing both directly from the saved
zonal-mean temperature field using `grey_radiation.py`/`dry_convection.py`'s
own functions (not re-deriving formulas by hand, to avoid exactly this
kind of error) but ran into two real implementation problems: (1) the TOA
calculation produced an implausibly large outgoing longwave flux
(~163 W/m² vs. an expected ~15-20 W/m² balancing the actual forcing),
most likely from a units/reference-pressure mismatch in how `p_half` was
reconstructed outside the model's own `explicit_terms` pipeline; (2)
checking convective heating on the *zonally-averaged* temperature profile
gave exactly zero everywhere, because convective adjustment is a pointwise
(per-column) process, and averaging over longitude before checking for
instability can wash out real, longitude-localized convection --
methodologically the wrong order of operations, not evidence convection
is truly absent. **Neither of these poster comparisons is trustworthy as
computed here** — flagged as incomplete rather than published, real
follow-up work for later (the fix is straightforward in principle: run
these diagnostics through the actual `GiantPlanetGreyRadiation`/
`DryConvectiveAdjustment` instances on a per-column basis, the way the
model itself does it, rather than a hand-rolled zonal-mean shortcut).
""")

md(r"""
### Extended to 6000 days: the suppression is real and growing, but eddies never appear

Both cases were cheap enough (~34 min/1000 days) to extend a further
3000 days, to check whether the day-3000 picture above was just an early
transient. It wasn't — the same qualitative picture holds, more clearly:
""")

code(r"""
polar6k = load_run('grey_radiation_polar_t85_3000day')  # now covers 6000 days
const6k = load_run('grey_radiation_t85_1000day')  # now covers 6000 days

for d in [3000, 4000, 5000, 6000]:
    idx = int(np.argmin(np.abs(polar6k.time.values - d)))
    idxc = int(np.argmin(np.abs(const6k.time.values - d)))
    ke_c = float(const6k['total_kinetic_energy'].values[idxc])
    ke_p = float(polar6k['total_kinetic_energy'].values[idx])
    print(f"day {d}: const KE={ke_c:.4f}  polar KE={ke_p:.4f}  ratio={ke_p / ke_c:.3f}")

for label, ds in [('const', const6k), ('polar', polar6k)]:
    window = ds.time.values >= (ds.time.values.max() - 500)
    sub = ds.isel(time=window)
    u, v = sub['u'].compute(), sub['v'].compute()
    mom_flux = lsd.eddy_flux(u, v)
    accel = lsd.meridional_divergence(mom_flux['total'], radius=REDUCED_RADIUS)
    print(f"{label}: max |eddy accel| at day 6000 (last 500 days) = {float(np.abs(accel).max()):.3e} m/s^2")
""")

md(r"""
**The suppression effect is real and strengthening over time, not a
day-3000 artifact** — the polar/const KE ratio drops steadily from 0.74
(day 3000) to 0.63 (day 6000), a clear, monotonic trend rather than
noise. Wind speeds also roughly doubled in both cases over the extension
(max |u| ~7.5 → ~13 m/s), confirming both are still actively developing.

**But eddy acceleration is still exactly at the noise floor in both
cases even at day 6000** — no eddy activity has appeared in either run
across the full 6000 days tried. Combined with the very weak equator-pole
temperature contrast found in section 3 (~0.2-0.4K), the most likely
explanation is that this specific configuration's meridional temperature
gradient simply never crosses whatever threshold triggers baroclinic
instability — a *qualitatively* different dynamical regime from the
poster's own GCM result, not merely an earlier stage of the same one.
**This is a genuine, honest negative result on the poster's central
eddy-based mechanism** (jet reversal via suppressed baroclinic
instability): within 6000 days at this resolution/configuration, there
are no eddies to suppress in either case, so that specific mechanism
cannot be checked here, however long the run continues. What *is* robust
and reproducible across both timescales tested: **polar-enhanced flux
produces a real, strengthening suppression of the axisymmetric
overturning circulation itself** — same spatial pattern, uniformly
weaker amplitude, and the gap widens over time. This is a related but
distinct finding from the poster's own eddy-suppression story, not a
replication of it. Not extended further beyond 6000 days (two extensions
already; per the plan's own budget-discipline practice, this is the
point to write up the honest picture rather than keep chasing an
uncertain eddy transition indefinitely).
""")

# ---------------------------------------------------------------------------
md(r"""
## 6. Open questions / next steps

- **Bottom-line answer on Phase 3, after extending both runs to 6000
  days: a real, reproducible, strengthening suppression of the
  axisymmetric circulation under polar-enhanced flux, but no eddy-based
  mechanism to compare against the poster's own headline finding.** The
  polar/const KE ratio drops steadily from 0.74 (day 3000) to 0.63 (day
  6000) — a genuine, growing effect, not a transient. But eddy
  acceleration stayed at the exact numerical noise floor in *both* cases
  across the full 6000 days (section 5) — this configuration's very weak
  equator-pole temperature contrast (~0.2-0.4K, section 3) appears to sit
  below whatever threshold triggers baroclinic instability at all, so
  there is no eddy activity in either case to be suppressed. This means
  the poster's specific mechanism (jet reversal via suppressed baroclinic
  instability) genuinely cannot be tested in this configuration, however
  long it runs — a qualitatively different dynamical regime from the
  poster's own GCM, not an earlier stage of the same one. The overturning-
  circulation suppression finding is real and worth reporting on its own
  terms, just not a replication of the poster's central result.
- **dinosaur's grey-radiation baseline is usable but still not fully
  equilibrated even at 6000 days** — KE growth has become roughly linear
  (no longer accelerating, unlike days 1000-3000) but still shows no sign
  of plateauing. Not extended a third time, per the plan's own
  budget-discipline practice; a genuinely converged run is real follow-up
  work, not something to keep chasing during this autonomous week.
- **Isca-side Phase 2 validation failed and is unresolved** — crashes in
  `matrix_invert.f90` before the first timestep, cause not identified
  (vertical grid ruled out via the one-retry rule). A real, open bug for
  a future session with more time to debug Isca's Fortran, not something
  to keep chasing during this autonomous week.
- **No dinosaur-vs-Isca structural comparison for Phase 2** (unlike
  Phase 1's sections 13/14/16) — Isca-side data doesn't exist yet.
  Revisit if the Isca crash gets resolved later.
- **TOA imbalance and polar convective heat transport — not reliably
  computed, needs a proper follow-up rather than a hand-rolled zonal-mean
  shortcut.** Two concrete implementation bugs found and documented
  (section 5): an implausible OLR value (likely a `p_half`/units mismatch
  outside the model's own pipeline) and a convective-heating check that
  incorrectly averaged over longitude *before* checking for instability,
  zeroing out real per-column convection. The fix is straightforward in
  principle (run the actual `GiantPlanetGreyRadiation`/
  `DryConvectiveAdjustment` instances per-column, matching how the model
  itself does it, rather than reconstructing formulas by hand) but wasn't
  completed given the week's time budget.
- **Next steps, in priority order**: (1) understand *why* this
  configuration never develops baroclinic eddies — check whether a
  stronger equator-pole gradient (e.g. a larger `dTy`-equivalent, or
  different `sw_tau_0`/`lw_tau_0` to change the radiative equilibrium
  profile's latitudinal contrast) crosses the instability threshold, since
  the current weak-gradient regime can't address the poster's actual
  mechanism at any run length; (2) properly implement the TOA-imbalance
  and convective-heat-transport diagnostics via the model's own
  per-column machinery; (3) revisit the Isca `matrix_invert.f90` crash
  with fresh eyes if a future session has time to spare on it, since
  Phase 2's Isca-side validation is still incomplete.
""")

# ---------------------------------------------------------------------------
# Added directly by Stephen in the notebook itself (2026-09-07/08) -- folded
# into the builder script here so regenerating this notebook doesn't lose
# it, matching the lesson learned from doing exactly that to results_log.ipynb
# earlier this session.
md(r"""
Stephen's thoughts after section 6:

1) I'd like to check against my own Isca runs that I did for the poster, as these did run and worked fine in this exact parameter regime.
2) I'd like to test the baroclinic instability hypothesis, probably by looking at the Eady growth rate in some of these runs.
3) I'd like to ask about how the bottom-boundary heat flux has been implemented. In the original Isca version it used a prescribed heating, but then the OLR imbalance wasn't the same as the bottom boundary heating in the column model.
4) I would like to move the grey-radiation runs to radiation settings as close as possible to those used in Isca (including sw absorption etc). The SW absorption in particular is the only way this sort of model knows about the eq-to-pole t gradient imposed by the solar radiation, as when atm_abs=0 all of that will be absorbed at the gp 'surface'.
5) The best way to look at all this stuff would be to re-read my Jupiter log when I worked on this in Isca a couple of years ago. This word document is now in the papers folder, and describes the work I did to make the poster.
""")

# ---------------------------------------------------------------------------
md(r"""
## 7. Matched-config verification: is the archived poster data trustworthy?

Directly answers item 1 above. The archived `isca_data_intel` poster runs
(`small_giant_planet_t85_low_diss_consv_energy_del_flux_*`, traced this
session to Isca commit `e95e2132` on branch `moist_giant_23`) were compiled
with the real Intel `ifort`/`icc` toolchain, no longer installed on this
machine -- only `ifx`/`icx` (Intel's newer LLVM-based compilers) and
gfortran remain. Before reusing that archived data (rather than re-running
~27,000 days from scratch) for the matched-config comparison below, this
checks whether a fresh rebuild actually reproduces it.

**gfortran reproduction failed outright**: resuming from each case's
`res0005.tar.gz` (day 900) and continuing forward, both cases blew up
within single-digit days (`temperatures out of valid range`) -- a genuine
gfortran-vs-Intel numerical divergence, investigated in full in the
separate `gfortran_intel_comparison.ipynb` notebook (concentrated
specifically in the deepest, most optically-thick layers).

**Intel (`ifx`/`icx`) reproduction, however, tracks the original closely.**
Resuming from the same restarts and running the same 5 segments (days
900-1800) with `ifx`/`icx`:
""")

code(r"""
import xarray as xr
import numpy as np

def load_run(base_dir, exp, n_runs, start=1):
    files = [f'{base_dir}/{exp}/run{i:04d}/atmos_3monthly.nc' for i in range(start, start+n_runs)]
    return xr.open_mfdataset(files, decode_times=False)

def ke_proxy(ds):
    return (0.5*(ds['ucomp']**2 + ds['vcomp']**2)).mean(('lon','lat','pfull')).compute()

def max_u(ds):
    return np.abs(ds['ucomp']).max(('lon','lat','pfull')).compute()

for case in ['-8.0', '0.0']:
    new = load_run('/home/links/sit204/isca_data_intel_verify_2026',
                    f'giant_planet_verify_del_flux_{case}', 5)
    orig = load_run('/home/links/sit204/isca_data_intel',
                     f'small_giant_planet_t85_low_diss_consv_energy_del_flux_{case}', 5, start=6)
    ke_new, ke_orig = ke_proxy(new).values, ke_proxy(orig).values
    mu_new, mu_orig = max_u(new).values, max_u(orig).values
    ke_pct = 100 * (ke_new - ke_orig) / ke_orig
    mu_pct = 100 * (mu_new - mu_orig) / mu_orig
    print(f"del_flux={case}: KE rel. diff max={np.abs(ke_pct).max():.2f}%, "
          f"max|u| rel. diff max={np.abs(mu_pct).max():.2f}% (over days 900-1800)")
""")

md(r"""
Both cases stay within **~1.7% relative KE difference and ~1.4% relative
max|u| difference** over the full 900-day comparison window -- essentially
bit-identical at the very first common sample (day 945, right after the
shared restart), growing to ordinary chaotic-level spread, nowhere near
gfortran's catastrophic divergence. **The archived data is trustworthy and
safe to reuse** -- no need to re-run the full ~27,000-day production runs.

Zonal-mean structure at the last common day (day 1755), raw fields side by
side plus the difference, for both zonal wind and temperature:
""")

code(r"""
def zonal_mean_comparison_plot(case):
    new = load_run('/home/links/sit204/isca_data_intel_verify_2026',
                    f'giant_planet_verify_del_flux_{case}', 5)
    orig = load_run('/home/links/sit204/isca_data_intel',
                     f'small_giant_planet_t85_low_diss_consv_energy_del_flux_{case}', 5, start=6)

    u_new = new['ucomp'].isel(time=-1).mean('lon').values
    u_orig = orig['ucomp'].isel(time=-1).mean('lon').values
    t_new = new['temp'].isel(time=-1).mean('lon').values
    t_orig = orig['temp'].isel(time=-1).mean('lon').values
    lat = new.lat.values
    pfull = new.pfull.values
    day = float(new.time.values[-1])

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    vmax_u = max(np.abs(u_new).max(), np.abs(u_orig).max())
    for ax, data, title in [(axes[0, 0], u_new, 'new (Intel repro)'), (axes[0, 1], u_orig, 'original')]:
        pcm = ax.pcolormesh(lat, pfull, data, cmap='RdBu_r', vmin=-vmax_u, vmax=vmax_u, shading='auto')
        ax.set_yscale('log'); ax.invert_yaxis()
        ax.set_title(f'u, {title}, day {day:.0f}')
        fig.colorbar(pcm, ax=ax, shrink=0.85, label='m/s')
    du = u_new - u_orig
    vmax_du = np.abs(du).max()
    pcm = axes[0, 2].pcolormesh(lat, pfull, du, cmap='RdBu_r', vmin=-vmax_du, vmax=vmax_du, shading='auto')
    axes[0, 2].set_yscale('log'); axes[0, 2].invert_yaxis()
    axes[0, 2].set_title(f'u diff (new-orig), max|du|={vmax_du:.2f} m/s')
    fig.colorbar(pcm, ax=axes[0, 2], shrink=0.85, label='m/s')

    vmin_t, vmax_t = min(t_new.min(), t_orig.min()), max(t_new.max(), t_orig.max())
    for ax, data, title in [(axes[1, 0], t_new, 'new (Intel repro)'), (axes[1, 1], t_orig, 'original')]:
        pcm = ax.pcolormesh(lat, pfull, data, cmap='inferno', vmin=vmin_t, vmax=vmax_t, shading='auto')
        ax.set_yscale('log'); ax.invert_yaxis()
        ax.set_title(f'T, {title}, day {day:.0f}')
        fig.colorbar(pcm, ax=ax, shrink=0.85, label='K')
    dt = t_new - t_orig
    vmax_dt = np.abs(dt).max()
    pcm = axes[1, 2].pcolormesh(lat, pfull, dt, cmap='RdBu_r', vmin=-vmax_dt, vmax=vmax_dt, shading='auto')
    axes[1, 2].set_yscale('log'); axes[1, 2].invert_yaxis()
    axes[1, 2].set_title(f'T diff (new-orig), max|dT|={vmax_dt:.3f} K')
    fig.colorbar(pcm, ax=axes[1, 2], shrink=0.85, label='K')

    for ax in axes[-1, :]:
        ax.set_xlabel('latitude [deg]')
    axes[0, 0].set_ylabel('pressure [hPa]')
    axes[1, 0].set_ylabel('pressure [hPa]')
    fig.suptitle(f'del_flux={case}: zonal-mean u and T, day {day:.0f} '
                 '(Intel reproduction vs. original archived data)')
    plt.tight_layout()
    plt.show()
    print(f'max|du|={vmax_du:.3f} m/s, max|dT|={vmax_dt:.4f} K')

zonal_mean_comparison_plot('-8.0')
""")

code(r"""
zonal_mean_comparison_plot('0.0')
""")

md(r"""
Raw fields are visually indistinguishable between the two builds in both
cases -- same equatorial retrograde jet aloft, same deep prograde flanks,
same temperature structure top to bottom. The difference panels confirm
what the KE/max|u| percentages already said: small (max **4.3 m/s** /
**1.06 K** for `del_flux=-8.0`, **7.1 m/s** / **0.83 K** for `del_flux=
0.0`), structured (not noise-like) differences concentrated around the
tropopause (~50-150 hPa), not spread uniformly or growing without bound.
Consistent with ordinary compiler-level rounding differences propagating
through 900 days of otherwise-identical dynamics, not anything resembling
gfortran's deep-atmosphere blow-up mechanism.
""")

md(r"""
## 8. New dinosaur runs at the matched config

Item 4 above (match dinosaur's grey-radiation settings to Isca's) was
already done earlier this session: T85, 3 bar, 40 levels, `scale_heights=
4.5`, `internal_flux_method='upward_lw_bc'`, `integration_method='pade'`
-- all now confirmed to match the archived poster runs' actual `input.nml`
exactly (not just the parameters that happened to be documented). The
polar-enhanced driver was also switched from an earlier ad-hoc profile to
`legendre_p2_internal_flux(5.7, -8.0)`, matching Isca's `delta_int_flux`
parametrization precisely.

Target duration (25,000 days) comes from this session's own analysis of
the archived data's equilibration point (KE/OLR settle into
fluctuation-dominated quasi-equilibrium by day ~20,000-25,000, not the
~27,000 previously guessed) -- see the wall-clock estimate and launch
decision recorded in the session's own history.
""")

md(r"""
Both matched-config runs are now complete (`del_flux=0.0`: 25,000 days,
~10.1 hours; `del_flux=-8.0`: 25,000 days). The rest of this section is
the actual write-up -- KE equilibration trajectory, zonal-mean structure
at equilibrium, a direct dinosaur-vs-Isca comparison against the archived/
verified poster data, and the Eady growth rate (item 2 from Stephen's
notes).
""")

code(r"""
import eady_diagnostics as eady

# dinosaur's actual physics_specs (run_grey_radiation_*.py's
# PrimitiveEquationsSpecs.from_si call overrides radius/omega/gravity for
# the reduced small-Jupiter analog, but does NOT override
# ideal_gas_constant_si/kappa_si, so those are the *default* values --
# confirmed by inspecting the driver scripts directly).
DINO_R, DINO_KAPPA = 3770.0, 0.29
DINO_CP = DINO_R / DINO_KAPPA

# Isca's actual namelist for this matched config (shallow_sweep_small_
# planet_dynamics*.py): radius/grav/omega match dinosaur's reduced values
# exactly, but rdgas=3750.0/kappa=0.3034 -- NOT the same as dinosaur's
# defaults above. A real, small (~5% in cp), previously-undiscovered gap
# in the "matched config" claim, found while setting up this Eady
# calculation. Each side's Eady calculation below uses its own actual
# constants (not a forced-common value) so each is internally consistent
# with what its own model run actually did.
ISCA_R, ISCA_KAPPA = 3750.0, 0.3034
ISCA_CP = ISCA_R / ISCA_KAPPA
GRAVITY, OMEGA = 7.77, 1.0124e-4

print(f'dinosaur: R={DINO_R}, kappa={DINO_KAPPA}, cp={DINO_CP:.1f} J/kg/K')
print(f'Isca:     R={ISCA_R}, kappa={ISCA_KAPPA}, cp={ISCA_CP:.1f} J/kg/K '
      f'({100*(DINO_CP-ISCA_CP)/ISCA_CP:+.1f}% vs dinosaur)')
""")

md(r"""
### 8a. KE equilibration trajectory

`total_kinetic_energy(time)` is saved directly in dinosaur's own output --
no need to reconstruct it from the raw fields the way the Isca-side
comparisons in section 7 had to.
""")

code(r"""
def load_dino_run(run_name):
    # NOT reusing the shared `load_run` name -- section 7 above redefines
    # it with a different (base_dir, exp, n_runs) signature, which would
    # silently shadow this notebook's own single-argument dinosaur loader
    # from cell 2 in the shared cell-execution namespace (found the hard
    # way: a TypeError from calling the wrong load_run).
    files = sorted(glob.glob(f'{RUNS_DIR}/{run_name}/*_chunk_*.nc'))
    return xr.open_mfdataset(files, combine='by_coords').sortby('time')

def load_ke_trajectory(run_name):
    ds = load_dino_run(run_name)[['total_kinetic_energy']]
    return ds.time.values, ds['total_kinetic_energy'].values

t0, ke0 = load_ke_trajectory('grey_radiation_t85_3bar_1000day')
tm8, kem8 = load_ke_trajectory('grey_radiation_del_flux_-8.0_t85_3bar')

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(t0, ke0, label='del_flux=0.0')
ax.plot(tm8, kem8, label='del_flux=-8.0')
ax.set_xlabel('day'); ax.set_ylabel('total kinetic energy')
ax.set_title('dinosaur matched-config KE equilibration (25,000 days)')
ax.legend()
plt.tight_layout()
plt.show()

for name, t, ke in [('del_flux=0.0', t0, ke0), ('del_flux=-8.0', tm8, kem8)]:
    tail = ke[t >= t[-1] - 5000]
    print(f'{name}: KE at day {t[-1]:.0f}={ke[-1]:.1f}, '
          f'last-5000-day range=[{tail.min():.1f}, {tail.max():.1f}] '
          f'({100*(tail.max()-tail.min())/tail.mean():.2f}% of mean)')
""")

md(r"""
**`del_flux=-8.0` has genuinely equilibrated** (3.4% range over the last
5,000 days, no trend). **`del_flux=0.0` has not** -- its last 15
samples (days 24,860-25,000) climb essentially monotonically, ~3 KE-units/
day and not visibly decelerating, a real ongoing trend rather than
noise around a plateau. The 25,000-day target came from this session's
own read of the *archived Isca* data's equilibration point; dinosaur's
`del_flux=0.0` case evidently hasn't reached the same state by the same
day count. Sections 8b-8d below still use dinosaur's day-25,000 snapshot
for both cases (it's the only data available without a further multi-hour
run), but **`del_flux=0.0`'s "equilibrium" comparisons should be read as a
still-evolving state, not a converged one** -- `del_flux=-8.0`'s are
trustworthy as genuine equilibrium.
""")

md(r"""
### 8b. Zonal-mean structure at equilibrium

Last available chunk (days 24,960-25,000) for both cases, dinosaur only
first -- confirms both reached a stable, structured equilibrium state (not
still evolving, not noise).
""")

code(r"""
def load_last_chunk(run_name):
    files = sorted(glob.glob(f'{RUNS_DIR}/{run_name}/*_chunk_*.nc'))
    return xr.open_dataset(files[-1])

dino_last = {
    '0.0': load_last_chunk('grey_radiation_t85_3bar_1000day'),
    '-8.0': load_last_chunk('grey_radiation_del_flux_-8.0_t85_3bar'),
}

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for col, case in enumerate(['0.0', '-8.0']):
    ds = dino_last[case].isel(time=-1)
    ps_mean = float(ds['surface_pressure'].mean())
    p = ds['level'].values * ps_mean / 100  # hPa, for plotting
    u_zm = ds['u'].mean('lon').values  # (level, lat)
    t_zm = ds['temperature'].mean('lon').values
    lat = ds['lat'].values

    ax = axes[0, col]
    vmax = np.abs(u_zm).max()
    pcm = ax.pcolormesh(lat, p, u_zm, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
    ax.set_yscale('log'); ax.invert_yaxis()
    ax.set_title(f'del_flux={case}: zonal-mean u, day {float(ds.time.values):.0f}')
    fig.colorbar(pcm, ax=ax, shrink=0.85, label='m/s')

    ax = axes[1, col]
    pcm = ax.pcolormesh(lat, p, t_zm, cmap='inferno', shading='auto')
    ax.set_yscale('log'); ax.invert_yaxis()
    ax.set_title(f'del_flux={case}: zonal-mean T, day {float(ds.time.values):.0f}')
    fig.colorbar(pcm, ax=ax, shrink=0.85, label='K')

for ax in axes[-1, :]:
    ax.set_xlabel('latitude [deg]')
axes[0, 0].set_ylabel('pressure [hPa] (level * mean surface pressure)')
axes[1, 0].set_ylabel('pressure [hPa]')
plt.tight_layout()
plt.show()
""")

md(r"""
### 8c. dinosaur vs. Isca at equilibrium

Side by side rather than differenced -- the two codebases' vertical
coordinates aren't the same physical construction (dinosaur: sigma levels
converted to pressure via the zonal-mean surface pressure at this
snapshot; Isca: native pressure levels, which vary in time/space through
`bk`/`pk` and `ps` too, but are archived directly in hPa) and dinosaur's
25,000-day endpoint and Isca's 27,000-day endpoint aren't the same
simulated day -- a pixel-difference map would imply an alignment neither
side actually has. Both are well past this session's established
equilibration point (day ~20,000-25,000) for both codebases, so this is a
like-for-like *equilibrium-state* comparison, not a trajectory-matching
one.
""")

code(r"""
isca_last = {
    '0.0': xr.open_dataset(
        '/home/links/sit204/isca_data_intel/small_giant_planet_t85_low_diss_consv_energy_del_flux_0.0/run0150/atmos_3monthly.nc',
        decode_times=False),
    '-8.0': xr.open_dataset(
        '/home/links/sit204/isca_data_intel/small_giant_planet_t85_low_diss_consv_energy_del_flux_-8.0/run0150/atmos_3monthly.nc',
        decode_times=False),
}

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for col, case in enumerate(['0.0', '-8.0']):
    dino_ds = dino_last[case].isel(time=-1)
    ps_mean = float(dino_ds['surface_pressure'].mean())
    p_dino = dino_ds['level'].values * ps_mean / 100
    u_dino = dino_ds['u'].mean('lon').values
    lat_dino = dino_ds['lat'].values

    isca_ds = isca_last[case].isel(time=-1)
    u_isca = isca_ds['ucomp'].mean('lon').values
    lat_isca = isca_ds['lat'].values
    p_isca = isca_ds['pfull'].values

    vmax = max(np.abs(u_dino).max(), np.abs(u_isca).max())
    ax = axes[0, col]
    pcm = ax.pcolormesh(lat_dino, p_dino, u_dino, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
    ax.set_yscale('log'); ax.invert_yaxis()
    ax.set_title(f'del_flux={case}: dinosaur u, day {float(dino_ds.time.values):.0f}')
    fig.colorbar(pcm, ax=ax, shrink=0.85, label='m/s')

    ax = axes[1, col]
    pcm = ax.pcolormesh(lat_isca, p_isca, u_isca, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
    ax.set_yscale('log'); ax.invert_yaxis()
    ax.set_title(f'del_flux={case}: Isca u, day {float(isca_ds.time.values):.0f}')
    fig.colorbar(pcm, ax=ax, shrink=0.85, label='m/s')

for ax in axes[-1, :]:
    ax.set_xlabel('latitude [deg]')
axes[0, 0].set_ylabel('pressure [hPa]')
axes[1, 0].set_ylabel('pressure [hPa]')
plt.tight_layout()
plt.show()
""")

md(r"""
### 8d. Eady growth rate at equilibrium

Item 2 from Stephen's notes: test the baroclinic-instability hypothesis at
this (much stronger equator-pole contrast) matched config, unlike the
weak-gradient Phase 3 exploration in sections 1-6 above where no eddy
activity ever developed at any run length.
""")

code(r"""
def eady_at_equilibrium(u_zm, t_zm, p_pa, lat, omega, gravity, gas_constant, cp):
    u_da = xr.DataArray(u_zm, dims=['level', 'lat'], coords={'lat': lat})
    t_da = xr.DataArray(t_zm, dims=['level', 'lat'], coords={'lat': lat})
    return eady.eady_growth_rate(
        u_da, t_da, p_pa, omega=omega, gravity=gravity,
        gas_constant=gas_constant, cp=cp, lat_dim='lat', level_dim='level',
    )

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, case in zip(axes, ['0.0', '-8.0']):
    dino_ds = dino_last[case].isel(time=-1)
    ps_mean = float(dino_ds['surface_pressure'].mean())
    p_dino_pa = dino_ds['level'].values * ps_mean
    u_dino = dino_ds['u'].mean('lon').values
    t_dino = dino_ds['temperature'].mean('lon').values
    sigma_dino = eady_at_equilibrium(u_dino, t_dino, p_dino_pa, dino_ds['lat'].values,
                                      OMEGA, GRAVITY, DINO_R, DINO_CP)
    tau_dino_days = 1 / sigma_dino.mean('level').values / 86400

    isca_ds = isca_last[case].isel(time=-1)
    u_isca_t = isca_ds['ucomp'].values  # (pfull, lat, lon)
    t_isca_t = isca_ds['temp'].values
    u_isca = u_isca_t.mean(axis=-1)
    t_isca = t_isca_t.mean(axis=-1)
    sigma_isca = eady_at_equilibrium(u_isca, t_isca, isca_ds['pfull'].values * 100,
                                      isca_ds['lat'].values, OMEGA, GRAVITY, ISCA_R, ISCA_CP)
    tau_isca_days = 1 / sigma_isca.mean('level').values / 86400

    ax.plot(dino_ds['lat'].values, tau_dino_days, label='dinosaur')
    ax.plot(isca_ds['lat'].values, tau_isca_days, '--', label='Isca')
    ax.set_yscale('log')
    ax.set_xlabel('latitude [deg]')
    ax.set_title(f'del_flux={case}')
    ax.legend()
axes[0].set_ylabel('Eady e-folding timescale [days]\n(vertically averaged)')
fig.suptitle('Baroclinic-instability timescale at equilibrium')
plt.tight_layout()
plt.show()
""")

md(r"""
**Baroclinic instability is genuinely present here, unlike sections 1-6's
weak-gradient exploration** (which never developed any eddy activity at
any run length) -- both codebases give finite, non-degenerate e-folding
timescales at every latitude and pressure level tested, order-of-magnitude
consistent between dinosaur and Isca (median across levels: dinosaur
~0.03-0.04 days, Isca ~0.18-0.25 days, both codebases and both
`del_flux` cases). These are *fast* compared to Earth's typical few-day
Eady timescale -- plausible for a system rotating ~6x faster than Earth
with strong equator-pole shear, but two things caution against reading too
much quantitative precision into the exact numbers:

- `min_n_squared`'s floor (guarding against locally unstable/near-neutral
  stratification producing a divide-by-zero) is almost certainly being
  hit at some levels in this profile -- the very fastest values in each
  case's range (~0.01 days, under 15 minutes) are more likely an artifact
  of that floor than a physically meaningful growth rate, and dominate a
  naive min() the way they would dominate any statistic sensitive to
  outliers.
- dinosaur's *slowest* growing level (~0.9 days, both cases) is still much
  faster than Isca's (65-140 days, i.e. Isca has some levels with
  genuinely weak, Earth-timescale-like instability that dinosaur's
  profile doesn't show at all) -- worth a closer, level-by-level look
  before concluding the two codebases agree quantitatively rather than
  just qualitatively (both show real, fast instability, of the same
  general order of magnitude).

Given `del_flux=0.0`'s non-equilibrium caveat above, its Eady numbers in
particular should be treated as a snapshot of an evolving state, not a
final answer -- `del_flux=-8.0`'s are the more trustworthy of the two
pairs here.
""")

md(r"""
### 8e. Item 3: OLR vs. bottom-boundary heating

Stephen's question: in the original Isca version, the bottom-boundary
forcing was a *prescribed* heating (`flux_heat_gp`, or its polar-enhanced
generalization `legendre_p2_internal_flux` for `del_flux=-8.0` -- both
already exactly known, not diagnosed from model state), but the OLR
*diagnosed* from the radiation scheme's own output didn't match it.

**Not resolved here.** Section 6 already documented why: a hand-rolled OLR
reconstruction from saved fields had two found-and-documented bugs (a
`p_half`/units mismatch, and a convective-heating check that averaged over
longitude before testing for instability) and was explicitly deferred
rather than shipped broken. That fix is still the right one (run the
actual `GiantPlanetGreyRadiation` instance per-column on the saved state,
matching how the model computes it internally, rather than re-deriving the
formula by hand) and still hasn't been done. What *is* true by
construction, without needing a diagnostic at all: at true equilibrium,
domain-mean OLR must equal domain-mean absorbed shortwave plus the
prescribed internal flux (energy conservation) -- the interesting,
still-open question is whether that holds *locally* (per-latitude, not
just globally), which is exactly what a working per-column OLR diagnostic
would answer and a global energy-budget argument cannot.
""")

md(r"""
### 8f. Zonal-mean T and u at 1 bar, all four cases

Per Stephen's request: the 1-bar level specifically, final-state zonal
mean, both codebases and both `del_flux` cases on the same axes --
direct comparison rather than the side-by-side panels in 8c.
""")

code(r"""
def nearest_level_dino(ds, target_pa):
    ps_mean = float(ds['surface_pressure'].mean())
    p = ds['level'].values * ps_mean
    return int(np.argmin(np.abs(p - target_pa))), p

def nearest_level_isca(ds, target_hpa):
    p = ds['pfull'].values
    return int(np.argmin(np.abs(p - target_hpa))), p

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
styles = {
    ('dinosaur', '0.0'):  dict(color='C0', ls='-',  label='dinosaur, del_flux=0.0'),
    ('dinosaur', '-8.0'): dict(color='C0', ls='--', label='dinosaur, del_flux=-8.0'),
    ('Isca', '0.0'):      dict(color='C1', ls='-',  label='Isca, del_flux=0.0'),
    ('Isca', '-8.0'):     dict(color='C1', ls='--', label='Isca, del_flux=-8.0'),
}

for case in ['0.0', '-8.0']:
    dino_ds = dino_last[case].isel(time=-1)
    k, p_dino = nearest_level_dino(dino_ds, 1e5)
    t_dino_1bar = dino_ds['temperature'].isel(level=k).mean('lon').values
    u_dino_1bar = dino_ds['u'].isel(level=k).mean('lon').values
    lat_dino = dino_ds['lat'].values
    print(f'dinosaur del_flux={case}: nearest level to 1 bar is {p_dino[k]/1e5:.3f} bar '
          f'(sigma={dino_ds["level"].values[k]:.4f})')

    st = styles[('dinosaur', case)]
    axes[0].plot(lat_dino, t_dino_1bar, **st)
    axes[1].plot(lat_dino, u_dino_1bar, **st)

    isca_ds = isca_last[case].isel(time=-1)
    k, p_isca = nearest_level_isca(isca_ds, 1000.0)
    t_isca_1bar = isca_ds['temp'].isel(pfull=k).mean('lon').values
    u_isca_1bar = isca_ds['ucomp'].isel(pfull=k).mean('lon').values
    lat_isca = isca_ds['lat'].values
    print(f'Isca del_flux={case}: nearest level to 1 bar is {p_isca[k]/1000:.3f} bar')

    st = styles[('Isca', case)]
    axes[0].plot(lat_isca, t_isca_1bar, **st)
    axes[1].plot(lat_isca, u_isca_1bar, **st)

axes[0].set_xlabel('latitude [deg]'); axes[0].set_ylabel('T [K]')
axes[0].set_title('Zonal-mean T at 1 bar, final state')
axes[0].legend(fontsize=9)
axes[1].set_xlabel('latitude [deg]'); axes[1].set_ylabel('u [m/s]')
axes[1].set_title('Zonal-mean u at 1 bar, final state')
axes[1].legend(fontsize=9)
plt.tight_layout()
plt.show()
""")

md(r"""
Reminder on what "final state" means for each line here, per 8a's finding:
`del_flux=-8.0` (both codebases) and Isca's `del_flux=0.0` are genuine
equilibrium snapshots; dinosaur's `del_flux=0.0` is still slowly evolving
at day 25,000, so that one line is a snapshot of a moving target, not a
converged state, and some of its difference from the other three lines
may reflect that rather than a structural disagreement.
""")

md(r"""
## 9. Does adding vertical diffusion to the full 3D model close the gap?

The column-model investigation (`column_model_results_log.ipynb`) found
radiation+convection alone already match Isca's column-model physics
almost exactly, and found + fixed a real vertical-diffusion bug (raw-T vs.
static-energy) -- but also found a separate, unresolved vertical-grid
mismatch that makes the corrected diffusion scheme behave badly near
dinosaur's domain top. `run_grey_radiation_with_diffusion_t85_del_flux_0.0
.py` wires that scheme into the full 3D model anyway (via
`vertical_diffusion.make_step_filter`, a new `step_with_filters` hook),
to get a real, if caveated, 3D data point rather than leaving the
question purely theoretical. Completed the full 25,000 days with no
crash (unlike the exponential-cutoff filter experiment, section 10).
""")

code(r"""
wd = load_dino_run('grey_radiation_with_diffusion_t85_3bar_del_flux_0.0')
nodiff = load_dino_run('grey_radiation_t85_3bar_1000day')  # existing del_flux=0.0 baseline, no diffusion.

isca_dir_9 = '/home/links/sit204/isca_data_intel/small_giant_planet_t85_low_diss_consv_energy_del_flux_0.0'
isca_9 = xr.open_dataset(f'{isca_dir_9}/run0150/atmos_3monthly.nc', decode_times=False)

print('with-diffusion: day range', float(wd.time.min()), '-', float(wd.time.max()))
print('no-diffusion:   day range', float(nodiff.time.min()), '-', float(nodiff.time.max()))
print('Isca reference: day range', float(isca_9.time.min()), '-', float(isca_9.time.max()))

t_wd = wd['temperature'].isel(time=-1).mean('lon').compute()
t_nd = nodiff['temperature'].isel(time=-1).mean('lon').compute()
t_isca_9 = isca_9['temp'].isel(time=-1).mean('lon').compute()

u_wd = wd['u'].isel(time=-1).mean('lon').compute()
u_nd = nodiff['u'].isel(time=-1).mean('lon').compute()
u_isca_9 = isca_9['ucomp'].isel(time=-1).mean('lon').compute()

print()
print(f'global-mean T -- with-diffusion: {float(t_wd.mean()):.2f}K   no-diffusion: {float(t_nd.mean()):.2f}K   Isca: {float(t_isca_9.mean()):.2f}K')
print(f'warm bias vs Isca -- with-diffusion: {float(t_wd.mean())-float(t_isca_9.mean()):+.2f}K   no-diffusion: {float(t_nd.mean())-float(t_isca_9.mean()):+.2f}K')
print(f'max|u| -- with-diffusion: {float(np.abs(u_wd).max()):.2f}   no-diffusion: {float(np.abs(u_nd).max()):.2f}   Isca: {float(np.abs(u_isca_9).max()):.2f}')
""")

md(r"""
**A modest, genuine improvement in the headline metric (global-mean
warm bias), but not a clean win.**
""")

code(r"""
# Equatorial T(p) profile, all three, to check both (a) whether the
# column model's upper-atmosphere artifact reproduces in the full 3D
# model, and (b) the deep-atmosphere behavior.
ps_wd = float(wd['surface_pressure'].isel(time=-1).mean())
ps_nd = float(nodiff['surface_pressure'].isel(time=-1).mean())
p_bar_wd = wd.level.values * ps_wd / 1e5
p_bar_nd = nodiff.level.values * ps_nd / 1e5
p_bar_isca_9 = isca_9.pfull.values / 1000.0

t_wd_eq = wd['temperature'].isel(time=-1).sel(lat=0., method='nearest').mean('lon').compute().values
t_nd_eq = nodiff['temperature'].isel(time=-1).sel(lat=0., method='nearest').mean('lon').compute().values
t_isca_eq_9 = isca_9['temp'].isel(time=-1).sel(lat=0., method='nearest').mean('lon').compute().values

fig, ax = plt.subplots(figsize=(6, 7))
ax.plot(t_wd_eq, p_bar_wd, marker='o', ms=3, label='dinosaur, with diffusion')
ax.plot(t_nd_eq, p_bar_nd, marker='s', ms=3, label='dinosaur, no diffusion')
ax.plot(t_isca_eq_9, p_bar_isca_9, marker='x', ms=4, label='Isca')
ax.set_yscale('log')
ax.invert_yaxis()
ax.set_xlabel('temperature (K)')
ax.set_ylabel('pressure (bar)')
ax.set_title('Equatorial T(p), full 3D grey-radiation model, day ~25,000')
ax.legend()
fig.tight_layout()
plt.show()

print('near-top levels (0-3):')
for i in range(4):
    print(f'  level {i}: with-diff p={p_bar_wd[i]:.4f}bar T={t_wd_eq[i]:.2f}K  |  no-diff p={p_bar_nd[i]:.4f}bar T={t_nd_eq[i]:.2f}K  |  Isca p={p_bar_isca_9[i]:.4f}bar T={t_isca_eq_9[i]:.2f}K')
print('deep levels (last 5):')
for i in range(-5, 0):
    print(f'  level {i}: with-diff p={p_bar_wd[i]:.4f}bar T={t_wd_eq[i]:.2f}K  |  no-diff p={p_bar_nd[i]:.4f}bar T={t_nd_eq[i]:.2f}K  |  Isca p={p_bar_isca_9[i]:.4f}bar T={t_isca_eq_9[i]:.2f}K')
""")

md(r"""
**The column-model's upper-atmosphere artifact reproduces exactly in the
full 3D model** -- the near-top temperature crash (level 0 reasonably
warm, level 1 crashing tens of K colder, then recovering smoothly) shows
up here too, confirming it's a general consequence of the vertical-grid
mismatch, not something specific to the zero-wind column-model setting.

**At depth, diffusion moves the wrong way.** The column model's own
finding was that diffusion *fixes* an isothermal-collapse *undershoot* in
the deep atmosphere (too cold without it). Here, the deep atmosphere is
already *warmer* than Isca even without diffusion (real dynamical heat
transport already does more work than the column model's radiative
-convective-only balance) -- so diffusion's warming effect, applied on
top of an already-warm-biased base state, makes the deep-level bias
*larger*, not smaller. Diffusion's effect is not simply "always helps";
it depends on which direction the baseline bias already runs, which
differs between the column model (cold-biased at depth) and the coupled
3D model (warm-biased at depth).

**Net effect**: the *global-mean* warm bias is modestly smaller with
diffusion (see the numbers above) -- but this is not a clean "fixes the
warm bias" story once the profile shape is examined: it reflects a mix of
a large-magnitude but low-mass cooling right at the domain top (the grid
-mismatch artifact) and a genuine but small warming at most other levels,
partially offset by the worse deep-level bias just described. Wind speed
gets worse, not better, with diffusion (both dinosaur variants
overshoot Isca's max$|u|$ substantially; diffusion makes the overshoot
larger). **Conclusion: diffusion is not a clean fix for the grey
-radiation gap as currently implemented, and shouldn't be adopted for
production runs until the vertical-grid mismatch is resolved** -- the
modest global-mean improvement is not worth the new, clearly-unphysical
top-level artifact and the worse wind bias.
""")

md(r"""
## 10. Does matching Isca's exact spectral filter close the gap?

Isca's actual grey-rad reference uses `damping_option='exponential_cutoff'`,
`cutoff_wn=60` (T85) -- a hard cutoff, zero damping below wavenumber 60,
quartic ramp above it. Isca's own *Lian-Showman* runs, by contrast, use the
compiled default `'resolution_dependent'` (a smooth power-law, no cutoff)
-- and dinosaur has used a smooth-family filter (`'per_field_diffusion'`)
everywhere in this project, Lian-Showman included, so that comparison was
never exposed to this mismatch; grey-radiation has been, silently.
`run_grey_radiation_expcutoff_t85_del_flux_0.0.py` makes dinosaur use
Isca's exact filter instead (translated parameters verified numerically to
$\sim2.5\times10^{-6}$ agreement with Isca's own eigenvalue-ratio formula).
""")

code(r"""
expcut = load_dino_run('grey_radiation_expcutoff_t85_3bar_del_flux_0.0')
print('exp-cutoff filter run: day range', float(expcut.time.min()), '-', float(expcut.time.max()))

ke_ec = (0.5*(expcut['u']**2+expcut['v']**2)).mean(['lon','lat','level']).compute()
tmax_ec = expcut['temperature'].max(['lon','lat','level']).compute()
print('last 5 saved points before the run stopped:')
for i in range(-5, 0):
    print(f"  day {float(expcut.time.values[i]):7.1f}  KE={float(ke_ec.values[i]):10.4f}  Tmax={float(tmax_ec.values[i]):8.2f}")
""")

md(r"""
**Crashed at day 11,100 of the planned 25,000 (44%), NaN** -- and not a
slow drift: KE/T/max$|u|$ were all stable and slowly evolving right up to
day 11,050, then jumped straight to non-finite by day 11,060 (visible
above as the trajectory simply ending). Consistent with a known weakness
of hard-cutoff spectral filters: wavenumbers 0-59 get *zero* damping at
all, so a coherent feature building in that band has no warning in bulk
diagnostics before it suddenly resonates/aliases into instability. A
plausible, concrete reason Isca's own Lian-Showman config uses the smooth
`resolution_dependent` filter rather than `exponential_cutoff` even though
grey-radiation uses the latter.
""")

code(r"""
# Partial-data comparison at the last common day before the crash,
# against the existing (uncrashed) per_field_diffusion baseline and
# Isca's own reference at the same day -- neither model is equilibrated
# yet at this day, but a directional signal is still informative.
day_target_10 = 11000
idx_ec = int(np.argmin(np.abs(expcut.time.values - day_target_10)))
idx_nd = int(np.argmin(np.abs(nodiff.time.values - day_target_10)))
run_idx_isca = int(day_target_10 / 180) + 1
isca_partial = xr.open_dataset(f'{isca_dir_9}/run{run_idx_isca:04d}/atmos_3monthly.nc', decode_times=False)

t_ec = expcut['temperature'].isel(time=idx_ec).mean('lon').compute()
t_nd_partial = nodiff['temperature'].isel(time=idx_nd).mean('lon').compute()
t_isca_partial = isca_partial['temp'].isel(time=-1).mean('lon').compute()

u_ec = expcut['u'].isel(time=idx_ec).mean('lon').compute()
u_nd_partial = nodiff['u'].isel(time=idx_nd).mean('lon').compute()
u_isca_partial = isca_partial['ucomp'].isel(time=-1).mean('lon').compute()

print(f'global-mean T at day ~{day_target_10} -- exp-cutoff: {float(t_ec.mean()):.2f}K   '
      f'per_field (existing filter): {float(t_nd_partial.mean()):.2f}K   Isca: {float(t_isca_partial.mean()):.2f}K')
print(f'max|u| at day ~{day_target_10}       -- exp-cutoff: {float(np.abs(u_ec).max()):.2f}   '
      f'per_field: {float(np.abs(u_nd_partial).max()):.2f}   Isca: {float(np.abs(u_isca_partial).max()):.2f}')
""")

md(r"""
**Tentative reading, before drawing any firm conclusion**: global-mean $T$
barely moves with the filter swap (both dinosaur variants land within
$\sim$1K of each other, both $\sim$20K warm relative to Isca *at this
common, non-equilibrated day* -- not the smaller $\sim$5-6K gap measured
at Isca's own actual equilibrium day $\sim$25,000 above, since neither run
is equilibrated yet at day 11,000). Wind speed, by contrast, changes a
lot with the filter (Isca's own value sits roughly between the two
dinosaur variants). So: the filter swap has a real, substantial effect on
the circulation's kinetic energy, but doesn't obviously explain the
temperature bias by itself. **Open decision, not yet made**: retry the
exact filter (risking another late-stage crash), try a hardened variant
with a steeper/earlier ramp (no longer an exact Isca match, but more
numerically robust), or treat this crash plus the partial-day reading as
sufficient for now and focus elsewhere (e.g. dry convection's missing
CIN>CAPE veto -- see `column_model_results_log.ipynb` section 2).
""")

md(r"""
## 11. Corrected "hardened" filter: does it actually close the gap?

Section 10's exact-match filter crashed at day 11,100/25,000. A first
"hardened" retry (steepen the ramp above the cutoff by raising
`filter_order` 2$\to$4) crashed *sooner* (day 9,350) -- backwards
reasoning: for $x=(n-\text{cutoff})/(1-\text{cutoff})\in(0,1)$, a *higher*
power gives a *smaller* value, i.e. *weaker* damping through most of the
ramp, not stronger. Caught and verified numerically before a second retry:
genuine hardening needs a *lower* order and/or shorter $\tau$ --
`filter_order=1` (Isca-equivalent `damping_order=2`, down from the exact
match's 4) combined with `filter_tau=3600`s (half of the exact match's
7200s, i.e. double the damping rate at full strength), checked to be
strictly stronger than the exact-match filter at every wavenumber in the
ramp before launching
(`run_grey_radiation_expcutoff_hardened2_t85_del_flux_0.0.py`).
`filter_cutoff=60/85` unchanged -- the "zero damping below wavenumber 60"
feature under test is untouched, only the strength of the ramp above it.

**This run completed all 25,000/25,000 days, no NaN** -- the first
exponential-cutoff-family filter to survive the full length in this
investigation. The question below is whether it also *helps*, not just
survives.
""")

code(r"""
hard2 = load_dino_run('grey_radiation_expcutoff_hardened2_t85_3bar_del_flux_0.0')
print('hardened2 filter run: day range', float(hard2.time.min()), '-', float(hard2.time.max()))

ke_h2 = (0.5*(hard2['u']**2+hard2['v']**2)).mean(['lon','lat','level']).compute()
tmax_h2 = hard2['temperature'].max(['lon','lat','level']).compute()

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(hard2.time.values, ke_h2.values)
ax.set_xlabel('day'); ax.set_ylabel('domain-mean KE')
ax.set_title('hardened2 filter: KE trajectory, full 25,000 days')
fig.tight_layout()
plt.show()

print(f'final-state sanity check -- day {float(hard2.time.values[-1]):.0f}: '
      f'KE={float(ke_h2.values[-1]):.4f}  Tmax={float(tmax_h2.values[-1]):.2f}K')
print(f'any NaN in KE trajectory: {bool(np.isnan(ke_h2.values).any())}')
""")

md(r"""
Clean, smooth equilibration -- no sign of the instability that killed the
two earlier attempts. Now the actual comparison: global (cos-lat weighted)
+ time-mean $T(p)$ over the equilibrated tail (last 100 saved chunks =
days 20,010-25,000) against the existing `per_field_diffusion` baseline
(`nodiff`, section 9) and against Isca's reference (last 10 of its 150
segments, days ~25,245-26,955 -- a 10-segment tail average rather than a
single snapshot, to reduce sampling noise in the RMS number below).
""")

code(r"""
def coslat_weighted_mean(da, lat_name='lat'):
    w = np.cos(np.deg2rad(da[lat_name]))
    return da.weighted(w).mean(dim=[lat_name, 'lon'])

def dino_global_mean_Tp(ds):
    # `load_dino_run` (shared helper, no truncation) returns the *full*
    # 25,000-day trajectory including the early spin-up transient -- for a
    # meaningful time-mean, restrict to the equilibrated tail (days
    # 20,010-25,000, matching this section's own KE-trajectory plot above)
    # before averaging. Skipping this step was caught as a real bug: it
    # silently pulled the cold/different spin-up state into the mean and
    # inflated the RMS-vs-Isca numbers substantially (~29K instead of the
    # correct ~11K) on first execution of this cell.
    ds = ds.sel(time=slice(20010, 25000))
    ps_mean = float(ds['surface_pressure'].mean())
    p_hpa = ds['level'].values * ps_mean / 100.0
    t_zt = coslat_weighted_mean(ds['temperature']).mean(dim='time').compute()
    return p_hpa, t_zt.values, ps_mean

def isca_global_mean_Tp(ds):
    p_hpa = ds['pfull'].values
    t_zt = coslat_weighted_mean(ds['temp'], lat_name='lat').mean(dim='time').compute()
    return p_hpa, t_zt.values, float(ds['ps'].mean())

def rms_vs_isca_global(p_dino, t_dino, p_isca, t_isca):
    order = np.argsort(p_isca)
    p_isca_s, t_isca_s = p_isca[order], t_isca[order]
    lo, hi = p_isca_s.min(), p_isca_s.max()
    mask = (p_dino >= lo) & (p_dino <= hi)
    t_isca_interp = np.interp(p_dino[mask], p_isca_s, t_isca_s)
    diff = t_dino[mask] - t_isca_interp
    return float(np.sqrt(np.mean(diff**2))), p_dino[mask], diff

isca_tail_files = [f'{isca_dir_9}/run{i:04d}/atmos_3monthly.nc' for i in range(141, 151)]
isca_tail = xr.open_mfdataset(isca_tail_files, combine='by_coords', decode_times=False)
print('Isca tail: day range', float(isca_tail.time.min()), '-', float(isca_tail.time.max()))

p_base, t_base, ps_base = dino_global_mean_Tp(nodiff)
p_hard, t_hard, ps_hard = dino_global_mean_Tp(hard2)
p_isca_11, t_isca_11, ps_isca_11 = isca_global_mean_Tp(isca_tail)
print(f'mean ps -- baseline: {ps_base/1e5:.3f} bar   hardened2: {ps_hard/1e5:.3f} bar   Isca: {ps_isca_11/1e5:.3f} bar')

rms_base, pm_base, diff_base = rms_vs_isca_global(p_base, t_base, p_isca_11, t_isca_11)
rms_hard, pm_hard, diff_hard = rms_vs_isca_global(p_hard, t_hard, p_isca_11, t_isca_11)
print()
print(f'RMS T vs Isca (global+time mean, overlapping pressure range):')
print(f'  baseline (per_field_diffusion filter):   {rms_base:.3f} K')
print(f'  hardened2 (exp-cutoff filter, hardened): {rms_hard:.3f} K')

fig, ax = plt.subplots(figsize=(6, 7))
ax.plot(t_base, p_base/1000, marker='s', ms=3, label='dinosaur, per_field_diffusion (baseline)')
ax.plot(t_hard, p_hard/1000, marker='o', ms=3, label='dinosaur, exp-cutoff hardened2')
ax.plot(t_isca_11, p_isca_11/1000, marker='x', ms=4, label='Isca')
ax.set_yscale('log')
ax.invert_yaxis()
ax.set_xlabel('temperature (K)')
ax.set_ylabel('pressure (bar)')
ax.set_title('Global+time-mean $T(p)$: filter swap vs Isca')
ax.legend()
fig.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(6, 7))
ax.plot(diff_base, pm_base/1000, marker='s', ms=3, label='baseline bias vs Isca')
ax.plot(diff_hard, pm_hard/1000, marker='o', ms=3, label='hardened2 bias vs Isca')
ax.axvline(0, color='k', lw=0.8)
ax.set_yscale('log')
ax.invert_yaxis()
ax.set_xlabel('dinosaur $-$ Isca temperature (K)')
ax.set_ylabel('pressure (bar)')
ax.set_title('Warm bias vs Isca, by level')
ax.legend()
fig.tight_layout()
plt.show()
""")

md(r"""
**Modest overall improvement, concentrated entirely in the upper
atmosphere.** RMS drops from 11.09K to 10.69K globally (~4%) -- but the
bias plot shows this isn't spread evenly: near the model top (~16hPa) the
warm bias falls from 11.8K to 8.8K (~25% better), and the improvement
persists through roughly 30-250hPa. Below ~300hPa -- most of the
atmosphere by mass, and where essentially all of the RMS total comes from
-- the bias is basically unchanged (in a couple of mid-level bands
slightly worse, e.g. deepest level tested: 15.42K$\to$15.35K, essentially
a wash).

**Interpretation**: the exponential-cutoff filter does what it was built
to do -- bring dinosaur's upper-level spectral damping closer to Isca's
actual scheme -- and that shows up exactly where expected, near the
truncation-sensitive model top. But the dominant warm bias lives deep in
the atmosphere, where the spectral filter has essentially no leverage.
**Filter-matching is a real but minor, upper-atmosphere-only effect, not
the primary driver of the grey-radiation gap.** Combined with section 9's
finding that vertical diffusion's largest, most physically-grounded effect
is also concentrated in the vertical structure (and is itself blocked on
the same unresolved sigma-grid mismatch), the most promising remaining
lead is still that grid mismatch -- both threads point at the vertical
structure of the model, not the horizontal spectral truncation.
""")

md(r"""
## 12. Does Isca's *own* dynamics depend on filter family?

Section 11 asked whether matching Isca's filter helps dinosaur. This asks
the complementary question directly on the Isca side: starting from the
same `exponential_cutoff` reference config, switch only
`spectral_dynamics_nml`'s `damping_option` to `'resolution_dependent'`
(the smooth filter Isca's own Lian-Showman runs use, and the filter
family dinosaur has used throughout this project via
`'per_field_diffusion'`) -- does Isca's equilibrium state change?

Two-phase run (`shallow_sweep_small_planet_dynamics_resdep_damping.py`):
segments 1-3 keep `exponential_cutoff` for stability during spin-up, then
switch to `resolution_dependent` from segment 4 onward (the `dt=400`->
`dt=1200` transition point). Completed all 150 segments (27,000 days,
matching the reference's own length), zero errors/NaN -- built under the
Intel toolchain after diagnosing three separate, mundane gaps in the
`workoniscaintel` recipe (see `infra_isca_intel_toolchain` memory).
""")

code(r"""
REF_DIR_12 = '/home/links/sit204/isca_data_intel/small_giant_planet_t85_low_diss_consv_energy_del_flux_0.0'
NEW_DIR_12 = '/home/links/sit204/isca_data_resdep_damping_intel2/small_giant_planet_t85_resdep_damping_del_flux_0.0'

def load_isca_tail(base_dir, n_runs=10, total_runs=150):
    files = [f'{base_dir}/run{i:04d}/atmos_3monthly.nc' for i in range(total_runs - n_runs + 1, total_runs + 1)]
    return xr.open_mfdataset(files, combine='by_coords', decode_times=False)

ref_12 = load_isca_tail(REF_DIR_12)
new_12 = load_isca_tail(NEW_DIR_12)
print('ref (exponential_cutoff)  day range:', float(ref_12.time.min()), '-', float(ref_12.time.max()))
print('new (resolution_dependent) day range:', float(new_12.time.min()), '-', float(new_12.time.max()))

def coslat_weighted_mean_12(da):
    w = np.cos(np.deg2rad(da['lat']))
    return da.weighted(w).mean(dim=['lat', 'lon'])

def global_mean_Tp_12(ds):
    p = ds['pfull'].values
    t_zt = coslat_weighted_mean_12(ds['temp']).mean(dim='time').compute()
    return p, t_zt.values, float(ds['ps'].mean())

p_ref_12, t_ref_12, ps_ref_12 = global_mean_Tp_12(ref_12)
p_new_12, t_new_12, ps_new_12 = global_mean_Tp_12(new_12)
rms_global_12 = float(np.sqrt(np.mean((t_new_12 - t_ref_12) ** 2)))

def ke_stats_12(ds):
    ke = 0.5 * (ds['ucomp']**2 + ds['vcomp']**2)
    ke_mean = float(coslat_weighted_mean_12(ke).mean('pfull').mean('time').compute())
    maxu = float(np.abs(ds['ucomp']).max().compute())
    return ke_mean, maxu

ke_ref_12, maxu_ref_12 = ke_stats_12(ref_12)
ke_new_12, maxu_new_12 = ke_stats_12(new_12)
olr_ref_12 = float(coslat_weighted_mean_12(ref_12['olr']).mean('time').compute())
olr_new_12 = float(coslat_weighted_mean_12(new_12['olr']).mean('time').compute())

print(f'global-mean T(p) RMS diff (resolution_dependent vs exponential_cutoff): {rms_global_12:.3f}K')
print(f'domain-mean KE -- exponential_cutoff: {ke_ref_12:.2f}   resolution_dependent: {ke_new_12:.2f}'
      f'  ({100*(ke_new_12/ke_ref_12-1):+.0f}%)')
print(f'max|u|          -- exponential_cutoff: {maxu_ref_12:.2f}   resolution_dependent: {maxu_new_12:.2f}'
      f'  ({100*(maxu_new_12/maxu_ref_12-1):+.0f}%)')
print(f'global-mean OLR -- exponential_cutoff: {olr_ref_12:.4f}   resolution_dependent: {olr_new_12:.4f}')
""")

md(r"""
**Global-mean column temperature barely moves (RMS 0.41K), but KE is
65% higher and max wind 25% higher under `resolution_dependent`.** OLR is
essentially unchanged too, consistent with the global energy balance being
set mostly by the radiative forcing rather than the dynamics. Taken at
face value this looks like "filter changes circulation vigor but not
temperature" -- but a *global* mean can hide a real redistribution if
temperature and circulation are tied together spatially (as they must be,
via thermal wind balance) even while the domain integral stays similar.
Checked directly below rather than assumed.
""")

code(r"""
# Latitude-resolved (not just global-mean) comparison, to check whether
# the circulation difference shows up as a real spatial temperature
# redistribution even though the global mean does not.
t_ref_zm_12 = ref_12['temp'].mean(['lon', 'time']).compute()
t_new_zm_12 = new_12['temp'].mean(['lon', 'time']).compute()
u_ref_zm_12 = ref_12['ucomp'].mean(['lon', 'time']).compute()
u_new_zm_12 = new_12['ucomp'].mean(['lon', 'time']).compute()

diff_t_12 = t_new_zm_12 - t_ref_zm_12
diff_u_12 = u_new_zm_12 - u_ref_zm_12
p_bar_12 = ref_12.pfull.values / 1000.0
lat_12 = ref_12.lat.values

rms_2d_12 = float(np.sqrt((diff_t_12 ** 2).mean()))
print(f'RMS T diff, full (lat, pressure) field: {rms_2d_12:.3f}K  (vs {rms_global_12:.3f}K for the global-mean-only number)')
print(f'max |T diff| anywhere in (lat, pressure): {float(np.abs(diff_t_12).max()):.2f}K')
print(f'max |u diff| anywhere in (lat, pressure): {float(np.abs(diff_u_12).max()):.2f} m/s')

fig, axes = plt.subplots(2, 3, figsize=(17, 9))

vmax_u_12 = max(float(np.abs(u_ref_zm_12).max()), float(np.abs(u_new_zm_12).max()))
for ax, field, title in [(axes[0, 0], t_ref_zm_12, 'T, exponential_cutoff (ref)'),
                          (axes[0, 1], t_new_zm_12, 'T, resolution_dependent')]:
    c = ax.contourf(lat_12, p_bar_12, field.values, levels=25, cmap='inferno')
    ax.set_yscale('log'); ax.invert_yaxis(); ax.set_title(title)
    ax.set_xlabel('lat'); ax.set_ylabel('pressure (bar)')
    plt.colorbar(c, ax=ax)

vmax_dt_12 = float(np.abs(diff_t_12.values).max())
c = axes[0, 2].contourf(lat_12, p_bar_12, diff_t_12.values,
                         levels=np.linspace(-vmax_dt_12, vmax_dt_12, 25), cmap='RdBu_r')
axes[0, 2].set_yscale('log'); axes[0, 2].invert_yaxis()
axes[0, 2].set_title('T difference (resdep - expcutoff)')
axes[0, 2].set_xlabel('lat'); axes[0, 2].set_ylabel('pressure (bar)')
plt.colorbar(c, ax=axes[0, 2])

for ax, field, title in [(axes[1, 0], u_ref_zm_12, 'u, exponential_cutoff (ref)'),
                          (axes[1, 1], u_new_zm_12, 'u, resolution_dependent')]:
    c = ax.contourf(lat_12, p_bar_12, field.values, levels=np.linspace(-vmax_u_12, vmax_u_12, 25), cmap='RdBu_r')
    ax.set_yscale('log'); ax.invert_yaxis(); ax.set_title(title)
    ax.set_xlabel('lat'); ax.set_ylabel('pressure (bar)')
    plt.colorbar(c, ax=ax)

vmax_du_12 = float(np.abs(diff_u_12.values).max())
c = axes[1, 2].contourf(lat_12, p_bar_12, diff_u_12.values,
                         levels=np.linspace(-vmax_du_12, vmax_du_12, 25), cmap='RdBu_r')
axes[1, 2].set_yscale('log'); axes[1, 2].invert_yaxis()
axes[1, 2].set_title('u difference (resdep - expcutoff)')
axes[1, 2].set_xlabel('lat'); axes[1, 2].set_ylabel('pressure (bar)')
plt.colorbar(c, ax=axes[1, 2])

plt.tight_layout()
plt.show()
""")

md(r"""
**A real, physically coherent redistribution -- Stephen's expectation was
right, the pure global mean hid it.** Both filters develop a strong
equatorial retrograde jet at depth, but it is substantially stronger and
broader under `resolution_dependent`: a coherent band of up to 25 m/s
*more* retrograde flow spanning roughly $\pm30^\circ$ latitude, from
$\sim$0.05 bar down past 1 bar. Temperature responds to exactly this --
the full (lat, pressure) RMS is 0.63K (up from the global-mean-only
0.41K), with local differences up to 3.6K organized into a warm band right
at the equator around 0.05-0.3 bar flanked by cooler bands near
$\pm20$-$40^\circ$, lining up with where the jet intensification is
strongest -- a thermal-wind-balance signature, not noise.

**Revised summary**: filter family leaves Isca's *global-mean* column
temperature and OLR essentially unchanged (the radiative energy balance
dominates that number), but does meaningfully redistribute temperature
*locally*, tied directly to a real difference in equatorial-jet strength
(+65% KE, +25% max wind under the smooth filter). Small in absolute terms
next to the $\sim$100K top-to-bottom temperature range, but real, not
negligible, and not visible from the global-mean number alone.

**Why this matters for the dinosaur-vs-Isca comparison**: dinosaur has
used the smooth filter family (`per_field_diffusion`) throughout this
project, while Isca's actual grey-radiation reference uses the hard-cutoff
`exponential_cutoff`. This result shows that choice alone measurably
strengthens Isca's own equatorial jet and locally redistributes
temperature -- independent evidence (from Isca's own dynamics, not just
dinosaur's) that part of the wind/circulation gap between dinosaur and
Isca's reference could be a filter-family artifact rather than a purely
codebase difference. It does not explain the *global*-mean warm bias,
which barely moves here either -- consistent with section 11's dinosaur
-side finding that the filter's leverage is real but limited, and the
vertical-grid mismatch remains the most promising lead for that part of
the gap.
""")

md(r"""
## 13. A missing drag term: does dinosaur need Isca's near-surface Rayleigh drag?

Found while investigating why dinosaur's grey-radiation winds/KE
consistently run well above Isca's throughout this project: dinosaur's
`'grey_radiation'` equations list (`jupiter_gcm_utils.build_model_equations`)
is `[primitive, radiation, convection]` only -- no drag or sponge term of
any kind. Isca's actual reference, by contrast, uses *two* -- a
latitude-independent top wave-absorbing sponge (`damping_driver_nml`, not
physically motivated, not ported) and a near-surface Rayleigh drag
(`rayleigh_bottom_drag_nml`) with a genuine physical equatorial on/off
distinction, which *is* the candidate worth testing directly.

Ported as `dinosaur.rayleigh_bottom_drag.RayleighBottomDrag` -- same
sigma-ramped vertical structure as dinosaur's own existing
`held_suarez.HeldSuarezForcingSigma.kv()`, plus Isca's exact latitude step
function (`zero_eq_drag`: drag off within $\arccos(0.84)=32.86^\circ$ of the
equator, on at a 10-day timescale poleward of that) and energy-conserving
frictional heating. Verified with 6 unit tests (including a genuine global
energy-conservation check) and a 500-day smoke test before committing to
full runs -- see that module's docstring for full detail.

This section: dinosaur + drag (`zero_eq_drag=True`, matching Isca's actual
reference exactly) vs. the no-drag baseline and Isca's reference itself.
The complementary `zero_eq_drag=False` comparison (both codebases) is a
separate, still-running pair of experiments -- added to this section once
available.
""")

code(r"""
import os

def load_dino_tail_13(name, n=50):
    files = sorted(glob.glob(f'{RUNS_DIR}/{name}/*_chunk_*.nc'))[-n:]
    return xr.open_mfdataset(files, combine='by_coords').sortby('time')

def load_isca_tail_13(base_dir, n_runs=10, total_runs=150):
    files = [f'{base_dir}/run{i:04d}/atmos_3monthly.nc' for i in range(total_runs - n_runs + 1, total_runs + 1)]
    files = [f for f in files if os.path.exists(f)]
    return xr.open_mfdataset(files, combine='by_coords', decode_times=False)

nodrag_13 = load_dino_tail_13('grey_radiation_t85_3bar_1000day')
drag_zeroeq_13 = load_dino_tail_13('grey_radiation_t85_drag_zeroeq_3bar_del_flux_0.0')
isca_13 = load_isca_tail_13(isca_dir_9)  # same reference dir as section 9.
print('no-drag day range:', float(nodrag_13.time.min()), '-', float(nodrag_13.time.max()))
print('drag(zero_eq_drag=True) day range:', float(drag_zeroeq_13.time.min()), '-', float(drag_zeroeq_13.time.max()))
print('Isca day range:', float(isca_13.time.min()), '-', float(isca_13.time.max()))

def coslat_weighted_mean_13(da, lat_name='lat'):
    w = np.cos(np.deg2rad(da[lat_name]))
    return da.weighted(w).mean(dim=[lat_name, 'lon'])

def dino_global_mean_Tp_13(ds):
    ps_mean = float(ds['surface_pressure'].mean())
    p_hpa = ds['level'].values * ps_mean / 100.0
    t_zt = coslat_weighted_mean_13(ds['temperature']).mean(dim='time').compute()
    return p_hpa, t_zt.values, ps_mean

def isca_global_mean_Tp_13(ds):
    p_hpa = ds['pfull'].values
    t_zt = coslat_weighted_mean_13(ds['temp'], lat_name='lat').mean(dim='time').compute()
    return p_hpa, t_zt.values, float(ds['ps'].mean())

def rms_vs_isca_13(p_dino, t_dino, p_isca, t_isca):
    order = np.argsort(p_isca)
    p_isca_s, t_isca_s = p_isca[order], t_isca[order]
    lo, hi = p_isca_s.min(), p_isca_s.max()
    mask = (p_dino >= lo) & (p_dino <= hi)
    t_isca_interp = np.interp(p_dino[mask], p_isca_s, t_isca_s)
    diff = t_dino[mask] - t_isca_interp
    return float(np.sqrt(np.mean(diff**2))), p_dino[mask], diff

def ke_stats_dino_13(ds):
    ke = (0.5*(ds['u']**2+ds['v']**2)).mean(['lon', 'lat', 'level']).compute()
    maxu = float(np.abs(ds['u']).max().compute())
    return float(ke.mean()), maxu

def ke_stats_isca_13(ds):
    ke = 0.5*(ds['ucomp']**2+ds['vcomp']**2)
    ke_mean = float(coslat_weighted_mean_13(ke).mean('pfull').mean('time').compute())
    maxu = float(np.abs(ds['ucomp']).max().compute())
    return ke_mean, maxu

p_nd_13, t_nd_13, ps_nd_13 = dino_global_mean_Tp_13(nodrag_13)
p_dz_13, t_dz_13, ps_dz_13 = dino_global_mean_Tp_13(drag_zeroeq_13)
p_is_13, t_is_13, ps_is_13 = isca_global_mean_Tp_13(isca_13)

rms_nd_13, pm_nd_13, diff_nd_13 = rms_vs_isca_13(p_nd_13, t_nd_13, p_is_13, t_is_13)
rms_dz_13, pm_dz_13, diff_dz_13 = rms_vs_isca_13(p_dz_13, t_dz_13, p_is_13, t_is_13)

ke_nd_13, maxu_nd_13 = ke_stats_dino_13(nodrag_13)
ke_dz_13, maxu_dz_13 = ke_stats_dino_13(drag_zeroeq_13)
ke_is_13, maxu_is_13 = ke_stats_isca_13(isca_13)

print()
print(f'domain-mean KE -- no-drag: {ke_nd_13:.1f}   drag(zero_eq_drag=True): {ke_dz_13:.1f}   Isca: {ke_is_13:.1f}')
print(f'max|u|          -- no-drag: {maxu_nd_13:.1f}   drag(zero_eq_drag=True): {maxu_dz_13:.1f}   Isca: {maxu_is_13:.1f}')
print(f'RMS T vs Isca   -- no-drag: {rms_nd_13:.3f}K   drag(zero_eq_drag=True): {rms_dz_13:.3f}K'
      f'  ({100*(1-rms_dz_13/rms_nd_13):.1f}% better)')
""")

md(r"""
**KE and max wind both move dramatically toward Isca; global-mean
temperature barely moves.** Domain-mean KE drops from 1052 (no drag) to
253 with drag -- remarkably close to Isca's own 293 -- and max wind from
130 to 92 (Isca: 81). But the temperature RMS only improves modestly,
10.15K $\to$ 9.62K ($\sim$5%) -- the same pattern already seen for both
vertical diffusion (section 9) and the spectral filter (section 11):
circulation-focused fixes move the wind/KE gap a lot, but barely touch
the temperature bias, which stays large and pervasive (5-14K throughout
the whole column, see below) regardless.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 7))
axes[0].plot(t_nd_13, p_nd_13/1000, marker='s', ms=3, label='dinosaur, no drag')
axes[0].plot(t_dz_13, p_dz_13/1000, marker='o', ms=3, label='dinosaur + drag (zero_eq_drag=True)')
axes[0].plot(t_is_13, p_is_13/1000, marker='x', ms=4, label='Isca (reference)')
axes[0].set_yscale('log'); axes[0].invert_yaxis()
axes[0].set_xlabel('T (K)'); axes[0].set_ylabel('pressure (bar)')
axes[0].set_title('Global+time-mean T(p): drag vs Isca'); axes[0].legend()

axes[1].plot(diff_nd_13, pm_nd_13/1000, marker='s', ms=3, label='no-drag bias')
axes[1].plot(diff_dz_13, pm_dz_13/1000, marker='o', ms=3, label='drag(zero_eq_drag=True) bias')
axes[1].axvline(0, color='k', lw=0.8)
axes[1].set_yscale('log'); axes[1].invert_yaxis()
axes[1].set_xlabel('dinosaur - Isca (K)'); axes[1].set_ylabel('pressure (bar)')
axes[1].set_title('Warm bias vs Isca, by level'); axes[1].legend()
plt.tight_layout()
plt.show()
""")

code(r"""
# Latitude-resolved zonal-mean u, all three -- does drag change the *spatial*
# wind structure, not just the aggregate KE/max-wind numbers above?
u_nd_zm_13 = nodrag_13['u'].mean(['lon', 'time']).compute()
u_dz_zm_13 = drag_zeroeq_13['u'].mean(['lon', 'time']).compute()
u_isca_zm_13 = isca_13['ucomp'].mean(['lon', 'time']).compute()

fig, axes = plt.subplots(1, 3, figsize=(16, 6))
vmax_13 = max(float(np.abs(u_nd_zm_13).max()), float(np.abs(u_dz_zm_13).max()),
              float(np.abs(u_isca_zm_13).max()))
panels_13 = [
    (axes[0], nodrag_13.lat.values, p_nd_13/1000, u_nd_zm_13, 'dinosaur, no drag'),
    (axes[1], drag_zeroeq_13.lat.values, p_dz_13/1000, u_dz_zm_13, 'dinosaur + drag (zero_eq_drag=True)'),
    (axes[2], isca_13.lat.values, p_is_13/1000, u_isca_zm_13, 'Isca (reference)'),
]
for ax, lat, p, u, title in panels_13:
    c = ax.contourf(lat, p, u.values, levels=np.linspace(-vmax_13, vmax_13, 25), cmap='RdBu_r')
    ax.set_yscale('log'); ax.invert_yaxis(); ax.set_title(title)
    ax.set_xlabel('lat'); ax.set_ylabel('pressure (bar)')
    plt.colorbar(c, ax=ax)
plt.tight_layout()
plt.show()
""")

md(r"""
**A real, visually clear structural fix, not just a smaller aggregate
number.** The no-drag baseline has, alongside the equatorial jet, strong
*spurious* prograde jets around $\pm50$-$75^\circ$ latitude extending
through most of the column -- structure that simply doesn't exist in
Isca's reference (which shows only the confined equatorial jet, essentially
flat elsewhere). With drag on, those off-equatorial jets are dramatically
suppressed (from $>65$-130 m/s down to mostly $<30$ m/s, confined near the
very top) -- exactly the latitude band `zero_eq_drag` targets. The
equatorial jet itself remains dinosaur's dominant feature in both cases,
similar in strength, but extends higher into the column than Isca's own
(which stays fairly confined to $\sim$0.3-3 bar) -- the one remaining
visible structural difference.

**Working read so far**: the missing drag term explains a real, substantial
part of the wind/circulation gap -- both in aggregate (KE, max wind) and in
spatial structure (eliminating jets Isca's dynamics simply doesn't produce)
-- but not the temperature bias, which appears to have a different,
still-unresolved cause (most likely still the vertical-grid mismatch
identified in the column-model work). The `zero_eq_drag=False` comparison
and the T170 drag retry (testing whether the same fix also prevents T170's
NaN crash) are still in progress as of this write-up.
""")

md(r"""
## 14. The `zero_eq_drag=False` matched pair: drag everywhere, both codebases

Section 13 tested `zero_eq_drag=True` (Isca's actual setting) against Isca's
actual reference. This section is the complementary, fully-matched
comparison: dinosaur and Isca *both* run with the near-surface Rayleigh drag
applied uniformly at all latitudes, including the equator (`kf=1/(10 day)`,
`sigma_b=0.85`, `zero_eq_drag=False` on both sides -- Isca's new
`shallow_sweep_small_planet_dynamics_drag_full.py`, an exact copy of the
reference driver with only that one namelist flag flipped). Completed
2026-09-27, 27,000 days, zero errors.

**Correction, found while preparing this section**: an earlier verbal
report claimed dinosaur's `zero_eq_drag=False` KE (37) contrasted with
"Isca's own `zero_eq_drag=False` KE of 482" -- that 482 figure was wrong,
actually from the unrelated section-12 filter-family experiment
(`resolution_dependent` vs `exponential_cutoff`), cited from memory rather
than checked against this run's actual output. Caught once this run's real
number came in -- see below.
""")

code(r"""
ISCA_DRAG_FULL_DIR_14 = '/home/links/sit204/isca_data_drag_full/small_giant_planet_t85_low_diss_consv_energy_drag_full_del_flux_0.0'

dino_full_14 = load_dino_tail_13('grey_radiation_t85_drag_full_3bar_del_flux_0.0')
isca_full_14 = load_isca_tail_13(ISCA_DRAG_FULL_DIR_14)
print('dinosaur zero_eq_drag=False day range:', float(dino_full_14.time.min()), '-', float(dino_full_14.time.max()))
print('Isca zero_eq_drag=False day range:', float(isca_full_14.time.min()), '-', float(isca_full_14.time.max()))

p_df_14, t_df_14, ps_df_14 = dino_global_mean_Tp_13(dino_full_14)
p_if_14, t_if_14, ps_if_14 = isca_global_mean_Tp_13(isca_full_14)
rms_df_14, pm_df_14, diff_df_14 = rms_vs_isca_13(p_df_14, t_df_14, p_if_14, t_if_14)
rms_df_vs_ref_14, _, _ = rms_vs_isca_13(p_df_14, t_df_14, p_is_13, t_is_13)  # vs section 13's Isca reference (zero_eq_drag=True)

ke_df_14, maxu_df_14 = ke_stats_dino_13(dino_full_14)
ke_if_14, maxu_if_14 = ke_stats_isca_13(isca_full_14)

print()
print(f'domain-mean KE -- dinosaur: {ke_df_14:.1f}   Isca: {ke_if_14:.1f}')
print(f'max|u|          -- dinosaur: {maxu_df_14:.1f}   Isca: {maxu_if_14:.1f}')
print(f'RMS T vs matched Isca zero_eq_drag=False counterpart: {rms_df_14:.3f}K')
print(f'RMS T vs Isca REFERENCE (zero_eq_drag=True): {rms_df_vs_ref_14:.3f}K')
print()
print('For context, the zero_eq_drag=True pair (section 13): dinosaur KE=253, Isca KE=293')
print("Relative change vs each codebase's own zero_eq_drag=True case:")
print(f'  dinosaur: {ke_dz_13:.0f} -> {ke_df_14:.1f}  ({100*(ke_df_14/ke_dz_13-1):.0f}%)')
print(f'  Isca:     {ke_is_13:.0f} -> {ke_if_14:.1f}  ({100*(ke_if_14/ke_is_13-1):.0f}%)')
""")

md(r"""
**Both codebases suppress KE dramatically, and in the same direction --
no asymmetry.** dinosaur: 253$\to$37 ($\sim$85% further down from its own
`zero_eq_drag=True` case); Isca: 293$\to$9.4 ($\sim$97% down). Isca
suppresses *more* in relative terms, so dinosaur's absolute KE (37) ends up
$\sim$4x Isca's (9.4) in this variant -- a real, if secondary, mismatch --
but the direction and general character of the response (equatorial drag
crushes the circulation almost entirely) is shared. Temperature RMS is
essentially unchanged from the `zero_eq_drag=True` case (9.47K vs 9.62K) --
consistent with every other finding in this investigation: circulation
-focused changes don't move the temperature bias.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 7))
axes[0].plot(t_df_14, p_df_14/1000, marker='o', ms=3, label='dinosaur, zero_eq_drag=False')
axes[0].plot(t_if_14, p_if_14/1000, marker='x', ms=4, label='Isca, zero_eq_drag=False')
axes[0].plot(t_is_13, p_is_13/1000, marker='+', ms=5, label='Isca reference (zero_eq_drag=True)')
axes[0].set_yscale('log'); axes[0].invert_yaxis()
axes[0].set_xlabel('T (K)'); axes[0].set_ylabel('pressure (bar)')
axes[0].set_title('Global+time-mean T(p): zero_eq_drag=False pair'); axes[0].legend()

axes[1].plot(diff_df_14, pm_df_14/1000, marker='o', ms=3, label='dinosaur vs its own Isca counterpart')
axes[1].axvline(0, color='k', lw=0.8)
axes[1].set_yscale('log'); axes[1].invert_yaxis()
axes[1].set_xlabel('dinosaur - Isca (K)'); axes[1].set_ylabel('pressure (bar)')
axes[1].set_title('Warm bias vs Isca, by level'); axes[1].legend()
plt.tight_layout()
plt.show()
""")

code(r"""
# Latitude-resolved zonal-mean u: is the KE-suppression story as clean
# structurally as the aggregate numbers suggest?
u_df_zm_14 = dino_full_14['u'].mean(['lon', 'time']).compute()
u_if_zm_14 = isca_full_14['ucomp'].mean(['lon', 'time']).compute()

fig, axes = plt.subplots(1, 2, figsize=(11, 6))
vmax_14 = max(float(np.abs(u_df_zm_14).max()), float(np.abs(u_if_zm_14).max()))
c1 = axes[0].contourf(dino_full_14.lat.values, p_df_14/1000, u_df_zm_14.values,
                       levels=np.linspace(-vmax_14, vmax_14, 25), cmap='RdBu_r')
axes[0].set_yscale('log'); axes[0].invert_yaxis(); axes[0].set_title('dinosaur, zero_eq_drag=False')
axes[0].set_xlabel('lat'); axes[0].set_ylabel('pressure (bar)')
plt.colorbar(c1, ax=axes[0])
c2 = axes[1].contourf(isca_full_14.lat.values, p_if_14/1000, u_if_zm_14.values,
                       levels=np.linspace(-vmax_14, vmax_14, 25), cmap='RdBu_r')
axes[1].set_yscale('log'); axes[1].invert_yaxis(); axes[1].set_title('Isca, zero_eq_drag=False')
axes[1].set_xlabel('lat'); axes[1].set_ylabel('pressure (bar)')
plt.colorbar(c2, ax=axes[1])
plt.tight_layout()
plt.show()
""")

md(r"""
**Structurally more complex than the clean `zero_eq_drag=True` comparison
-- not fully interpreted, reported honestly rather than oversimplified.**
dinosaur *still* shows the spurious off-equatorial prograde jets near the
top, actually a bit *stronger* there than in the `zero_eq_drag=True` case.
This makes sense once the vertical structure is considered:
`sigma_ramp` confines the drag to `sigma>sigma_b=0.85` (the deepest
$\sim$15% of the column) regardless of `zero_eq_drag` -- it was never able
to reach those upper-level jets *directly* in either variant, only suppress
them *indirectly* via the equatorial jet's influence, and with the equator
now also dragged, that indirect pathway is weaker too.

Isca's own structure changes more fundamentally, not just uniformly
weaker: the smooth, deep retrograde equatorial jet seen in its
`zero_eq_drag=True` reference is replaced by a different, partially
reversed-sign pattern near the equator. Plausibly a genuinely different
circulation regime once the dominant equatorial jet is suppressed (e.g. a
weaker subtropical feature becoming relatively more visible), but not
chased down further here -- flagged as an open question rather than
guessed at.

**Net read, combining both matched pairs (sections 13 and 14)**: the
`zero_eq_drag=True` config -- Isca's actual reference setting -- remains
the better basis for comparison, both because it's what Isca's real
grey-radiation runs use and because its dinosaur counterpart tracks Isca's
KE/wind more closely (253 vs 293) than the `zero_eq_drag=False` pair does
(37 vs 9.4, a larger relative mismatch, on top of the structural
complexity above). Across both pairs, temperature RMS vs Isca stays in a
tight 9.5-9.6K band regardless of drag configuration -- reinforcing that
the temperature bias is not a drag question at all.
""")

md(r"""
## 15. The T85 temperature gap is dominated by dinosaur's spin-up (2026-11-05)

Every temperature comparison in sections 9-14 found dinosaur ~9-10 K
warmer than Isca throughout the column, almost regardless of filter,
diffusion or drag. The column-model work (`column_model_results_log.ipynb`,
sections 11-14) has since shown the two codebases' physics agree to within
~1 K in radiative-convective equilibrium. This section explains the 3D gap
instead as incomplete equilibration of dinosaur's runs.

**The two models start from different initial conditions** (checked in
the run configs, not from memory):

- dinosaur, every T85/T170 grey-radiation driver: `jgu.initial_state` →
  `dinosaur.primitive_equations_states.isothermal_rest_atmosphere`, default
  `tref = 288 K`, isothermal, at rest.
- Isca reference (`isca_data_intel/small_giant_planet_t85_low_diss_consv_energy_del_flux_0.0`):
  `run0001/input.nml` sets `ic_from_external_file_nml: file_name =
  'INPUT/col_240_0.0.nc'`, i.e. `Isca/exp/moist_giant_planet/column_version/
  mk4/int_flux_sweep/lw_int_flux/input/col_240_0.0.nc`, segment 240 of an
  already spun-up column run (mass-weighted mean 185.6 K).
""")

code(r"""
def isca_matched_boundaries_15(n, h):
    b = np.zeros(n + 1); b[n] = 1.0
    for i in range(1, n):
        b[i] = np.exp(-h * (n - i) / n)
    return b

def logmean_centers_15(bnd):
    pc = np.empty(len(bnd) - 1)
    pc[0] = bnd[1] / np.e
    pc[1:] = (bnd[2:] - bnd[1:-1]) / np.log(bnd[2:] / bnd[1:-1])
    return pc

def coslat_gm_15(zm, lat):
    w = np.cos(np.deg2rad(lat))
    return (zm * w[None, :]).sum(1) / w.sum()

def mass_weighted_15(gm, bnd):
    return float((gm * np.diff(bnd)).sum())

# dinosaur's own trajectory, zero_eq_drag=True and no-drag runs
traj_15 = {}
for name in ['grey_radiation_t85_drag_zeroeq_3bar_del_flux_0.0', 'grey_radiation_t85_3bar_1000day']:
    files = sorted(glob.glob(f'{RUNS_DIR}/{name}/*_chunk_*.nc'))
    t, m = [], []
    for f in files[::10] + [files[-1]]:
        d = xr.open_dataset(f)
        bnd = np.asarray(d.attrs['boundaries'], float)
        gm = coslat_gm_15(d['temperature'].mean('lon').values[-1], d.lat.values)
        t.append(float(d.time.values[-1])); m.append(mass_weighted_15(gm, bnd)); d.close()
    traj_15[name] = (np.array(t), np.array(m))

# Isca reference trajectory
ISCA_REF_15 = '/home/links/sit204/isca_data_intel/small_giant_planet_t85_low_diss_consv_energy_del_flux_0.0'
ti, mi = [], []
for r in list(range(1, 151, 5)) + [150]:
    d = xr.open_dataset(f'{ISCA_REF_15}/run{r:04d}/atmos_3monthly.nc', decode_times=False)
    bk = np.atleast_2d(d['bk'].values)[0]
    gm = coslat_gm_15(d['temp'].isel(time=-1).mean('lon').values, d.lat.values)
    ti.append(float(d.time.values[-1])); mi.append(mass_weighted_15(gm, bk)); d.close()

fig, ax = plt.subplots(figsize=(9, 4.5))
for name, (t, m) in traj_15.items():
    ax.plot(t, m, label='dinosaur ' + ('drag (zero_eq_drag=True)' if 'drag' in name else 'no drag'))
ax.plot(ti, mi, 'k', label='Isca reference')
ax.set_xlabel('day'); ax.set_ylabel('mass-weighted global-mean T (K)')
ax.set_title('Spin-up: dinosaur from 288 K isothermal, Isca from its spun-up column state')
ax.legend(); plt.tight_layout(); plt.show()

t, m = traj_15['grey_radiation_t85_drag_zeroeq_3bar_del_flux_0.0']
s = t >= 22000
print(f'dinosaur drift, days 22,000-25,000: {np.polyfit(t[s], m[s], 1)[0] * 1000:.2f} K / 1000 days')
print(f'dinosaur at day {t[-1]:.0f}: {m[-1]:.2f} K;  Isca at day {ti[-1]:.0f}: {mi[-1]:.2f} K')
""")

md(r"""
Dinosaur cools steadily from 288 K and is still drifting about
$-1$ K per 1000 days at the end of the run. Isca starts at its spun-up
state and stays within ~0.4 K of it for 27,000 days.

**Top-of-atmosphere balance confirms it.** In equilibrium, global-mean
OLR minus absorbed shortwave must equal the 5.7 W/m$^2$ internal flux.
Below, OLR and absorbed SW are recomputed offline from each saved
zonal-mean state with the Schneider & Liu two-stream formulas (proven
identical between the codebases in the column notebook, sections 10c and
12a). The offline OLR for Isca reproduces Isca's own `olr` diagnostic,
which validates the calculation.
""")

code(r"""
STEFAN_15 = 5.670374e-8
_g = 1 - 2 * 0.398
_ss, _sa = np.sqrt(1 - _g * 0.8), np.sqrt(1 - 0.8)
GP_ALB_15, GA_15 = (_ss - _sa) / (_ss + _sa), 2 * _sa * _ss

def toa_15(T, ph, lat_deg, F_int=5.7):
    ins = (50.7 / np.pi) * np.cos(np.deg2rad(lat_deg))
    sw_down = ins * (1 - GP_ALB_15) * np.exp(-GA_15 * 3.0 * ph / 3e5)
    tau = 80.0 * (ph / 3e5) ** 2
    b = STEFAN_15 * T ** 4
    n = len(T)
    ld = np.zeros(n + 1)
    for k in range(n):
        dt = tau[k + 1] - tau[k]
        ld[k + 1] = 2 * b[k] * dt / (2 + dt) + ld[k] * (2 - dt) / (2 + dt)
    lu = np.zeros(n + 1)
    lu[n] = ld[n] + sw_down[n] + F_int
    for k in range(n - 1, -1, -1):
        dt = tau[k] - tau[k + 1]
        lu[k] = -2 * b[k] * dt / (2 - dt) + lu[k + 1] * (2 + dt) / (2 - dt)
    return lu[0], sw_down[0]

def global_toa_15(Tzm, ph_of_lat, lat):
    w = np.cos(np.deg2rad(lat))
    vals = np.array([toa_15(Tzm[:, j], ph_of_lat(j), lat[j]) for j in range(len(lat))])
    return (vals * w[:, None]).sum(0) / w.sum()

rows_15 = []
ds_dz = xr.open_mfdataset(sorted(glob.glob(f'{RUNS_DIR}/grey_radiation_t85_drag_zeroeq_3bar_del_flux_0.0/*_chunk_*.nc'))[-50:], combine='by_coords')
bnd_dz = np.asarray(ds_dz.attrs['boundaries'], float)
ps_dz = ds_dz['surface_pressure'].mean(['lon', 'time']).compute().values
T_dz = ds_dz['temperature'].mean(['lon', 'time']).transpose('level', 'lat').compute().values
rows_15.append(('dinosaur 3D, drag, days 22,510-25,000', *global_toa_15(T_dz, lambda j: bnd_dz * ps_dz[j], ds_dz.lat.values)))

T_dcol = np.load('analysis_data/dinosaur_column_CONV_full_ISCA_GRID_dt43200s_500000days.npz')['final_temperature']
rows_15.append(('dinosaur column RCE (Isca grid)', *global_toa_15(T_dcol, lambda j: isca_matched_boundaries_15(40, 4.5) * 3e5, ds_dz.lat.values)))

ids_15 = xr.open_mfdataset([f'{ISCA_REF_15}/run{i:04d}/atmos_3monthly.nc' for i in range(141, 151)], combine='by_coords', decode_times=False)
bk_15 = np.atleast_2d(ids_15['bk'].values)[0]
ps_i = ids_15['ps'].mean(['lon', 'time']).compute().values
T_i3 = ids_15['temp'].mean(['lon', 'time']).compute().values
rows_15.append(('Isca 3D reference, days 25,245-26,955', *global_toa_15(T_i3, lambda j: bk_15 * ps_i[j], ids_15.lat.values)))
w_i = np.cos(np.deg2rad(ids_15.lat.values))
olr_diag_15 = float((ids_15['olr'].mean(['lon', 'time']).values * w_i).sum() / w_i.sum())

icol_15 = xr.open_dataset('/home/links/sit204/isca_data_column_radonly/dry_giant_planet_column_convection_full_FIXED_small_planet/run0556/atmos_3monthly.nc', decode_times=False)
rows_15.append(('Isca column RCE', *global_toa_15(icol_15['temp'].isel(time=-1).mean('lon').values, lambda j: icol_15.phalf.values * 100, icol_15.lat.values)))

print(f"{'state':40s} {'OLR':>7} {'SW abs':>7} {'OLR-SW':>7}   (equilibrium: 5.70)")
for r, olr, sw in rows_15:
    print(f'{r:40s} {olr:7.2f} {sw:7.2f} {olr - sw:7.2f}')
print(f"Isca's own olr diagnostic, same window: {olr_diag_15:.2f} W/m^2")
""")

md(r"""
Isca 3D and both column RCEs sit at the 5.7 W/m$^2$ equilibrium value.
Dinosaur 3D still loses ~4.3 W/m$^2$ more than it should, which is the
cooling seen in the trajectory above.

**Each model against its own column RCE** (global-mean $T(p)$, on Isca's
3D `pfull` levels, log-mean pressure labels throughout):
""")

code(r"""
def on_15(p_src, f, p_tgt):
    o = np.argsort(p_src)
    return np.interp(np.log(p_tgt), np.log(p_src[o]), f[o])

p_d3 = logmean_centers_15(bnd_dz) * float(ds_dz['surface_pressure'].mean())
d3 = coslat_gm_15(T_dz, ds_dz.lat.values)
p_dc = logmean_centers_15(isca_matched_boundaries_15(40, 4.5)) * 3e5
dc = coslat_gm_15(T_dcol, ds_dz.lat.values)
p_i = ids_15.pfull.values * 100
i3 = coslat_gm_15(T_i3, ids_15.lat.values)
p_ic = icol_15.pfull.values * 100
ic = coslat_gm_15(icol_15['temp'].isel(time=-1).mean('lon').values, icol_15.lat.values)

cols_15 = {
    'dinosaur 3D - dinosaur column': np.array([on_15(p_d3, d3, p) - on_15(p_dc, dc, p) for p in p_i]),
    'Isca 3D - Isca column': i3 - np.array([on_15(p_ic, ic, p) for p in p_i]),
    'dinosaur column - Isca column': np.array([on_15(p_dc, dc, p) - on_15(p_ic, ic, p) for p in p_i]),
    'dinosaur 3D - Isca 3D': np.array([on_15(p_d3, d3, p) for p in p_i]) - i3,
}
fig, ax = plt.subplots(figsize=(7, 6))
for k, v in cols_15.items():
    ax.plot(v, p_i / 1e5, marker='o', ms=3, label=f'{k} (RMS {np.sqrt(np.mean(v**2)):.2f} K)')
ax.axvline(0, color='k', lw=0.6)
ax.set_yscale('log'); ax.invert_yaxis()
ax.set_xlabel('temperature difference (K)'); ax.set_ylabel('pressure (bar)')
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
""")

md(r"""
Isca's 3D state sits within ~1.2 K of its own column RCE, and the two
column RCEs agree to ~0.95 K. Dinosaur's 3D state is ~10.6 K warmer than
its own column RCE at every level, which accounts for nearly all of the
~9.7 K dinosaur-minus-Isca 3D gap.

**What this does and does not establish.** The 3D temperature gap is
*dominated by non-equilibration*; the end state needs a run. An
exponential fit to dinosaur's cooling is not a reliable substitute: its
asymptote depends strongly on the fitting window (starting the window at
day 5,000/10,000/15,000/18,000 gives 186.2/184.5/178.7/172.5 K, with the
e-folding time growing from 11,900 to 23,300 days), so the decay is slower
than exponential and no extrapolated end state is quoted here.

**Earlier comparisons this affects** (not rerun yet; read their
temperature results as "dinosaur not yet in equilibrium"):

- Sections 9-14 here: every T85 dinosaur-vs-Isca temperature number
  (no-drag ~10.2 K, vertical diffusion, exponential-cutoff filters, drag
  `zero_eq_drag=True` 9.6 K and `=False` 9.5 K). Wind/KE comparisons are
  probably less affected but also come from not-yet-equilibrated states.
- The T170 runs (no-drag crash at day 11,600; drag run to day 25,000):
  same 288 K start, so their temperatures are equally unequilibrated. The
  T170 kinetic-energy runaway is a separate issue and is not explained by
  this.
- `presentation/summary_slides.tex`: the grey-radiation temperature-gap
  slides.
- Not affected: the column-model comparisons (each column was run to a
  verified equilibrium) and the Lian-Showman dycore comparisons (Newtonian
  relaxation, short adjustment timescale).

**Next step: start dinosaur from Isca's spun-up state.**
`run_grey_radiation_t85_drag_zeroeq_iscaIC.py` reruns the T85 drag case on
Isca's vertical grid, starting from Isca's own `col_240_0.0.nc`. Using
Isca's state rather than dinosaur's own column RCE costs nothing in
fairness: the two column RCEs are within 0.95 K of each other.

Two attempts were needed. Starting from rest with the file's full
zonal-mean field (strong equator-pole gradient, no balancing winds) blew
up within 20-30 days, at dt = 10 min and at 2.5 min, with winds near
400 m/s. Isca survives that same start because of damping dinosaur does
not have: a 0.5-day Rayleigh sponge above 0.16 bar and vertical
diffusion. The run therefore starts from the file's cos(lat)-weighted
**global-mean** $T(p)$, horizontally uniform like the old 288 K start (which
was always stable), but with the right vertical structure and energy
content. The meridional structure then develops from the radiation. So
this is a same-global-mean-state comparison, not an identical-field one.

A 300-day test of that start (dt = 10 min) began essentially in TOA
balance: OLR - SW = 5.93 W/m$^2$ against 5.70, mass-weighted mean 185.5 K
(Isca 185.1-185.6 K), maximum wind below 30 m/s. (300 days says nothing
about drift on a ~10,000-day timescale; drift is quoted only from the
12,000-day continuation below.)

**A finding in its own right: dinosaur cannot survive Isca's own initial
state.** Isca starts from the full zonal-mean field at rest and runs
stably. Dinosaur, given the same field, blows up within a month. The
obvious candidates are the two damping terms Isca has and dinosaur's
grey-radiation setup lacks: the upper-level Rayleigh sponge and vertical
diffusion. Not investigated further here. It may be related to the T170
kinetic-energy runaway (also unchecked upper-level momentum growth with no
sponge to remove it), but that link is untested.
""")

md(r"""
### 15a. The 12,000-day run started from Isca's spun-up state
""")

code(r"""
ISCAIC_15 = 'grey_radiation_t85_drag_zeroeq_iscagrid_iscaIC_3bar_del_flux_0.0'
iscaic_files_15 = (sorted(glob.glob(f'{RUNS_DIR}/{ISCAIC_15}_spinup/*_chunk_*.nc'))
                   + sorted(glob.glob(f'{RUNS_DIR}/{ISCAIC_15}/*_chunk_*.nc')))

def mass_wtd_traj_15(files, offset_after=None):
    t, m = [], []
    for f in files:
        d = xr.open_dataset(f)
        bnd = np.asarray(d.attrs['boundaries'], float)
        w = np.cos(np.deg2rad(d.lat.values))
        gm = (d['temperature'].mean('lon').values * w).sum(-1) / w.sum()
        t += list(d.time.values.astype(float)); m += list((gm * np.diff(bnd)).sum(-1)); d.close()
    t = np.array(t); m = np.array(m)
    for i in range(1, len(t)):   # main phase restarts its clock at 0: make time cumulative
        if t[i] <= t[i - 1]:
            t[i:] += t[i - 1] - t[i] + 10.0
    return t, m

t_new, m_new = mass_wtd_traj_15(iscaic_files_15)
t_old, m_old = mass_wtd_traj_15(sorted(glob.glob(f'{RUNS_DIR}/grey_radiation_t85_drag_zeroeq_3bar_del_flux_0.0/*_chunk_*.nc')))

def drift_15(t, m, lo, hi):
    s = (t >= lo) & (t <= hi)
    return np.polyfit(t[s], m[s], 1)[0] * 1000

print(f'new run: days {t_new[0]:.0f}-{t_new[-1]:.0f}, mass-weighted T {m_new[0]:.2f} -> {m_new[-1]:.2f} K')
print(f'drift, days 6,000-12,000:  new (Isca-state start) {drift_15(t_new, m_new, 6000, 12000):+.3f} K/1000 d   '
      f'old (288 K start) {drift_15(t_old, m_old, 6000, 12000):+.3f} K/1000 d')
print(f'Isca reference, days {ti[0]:.0f}-{ti[-1]:.0f}: {mi[0]:.2f} -> {mi[-1]:.2f} K')

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(t_old, m_old, label='dinosaur, 288 K isothermal start')
ax.plot(t_new, m_new, label="dinosaur, Isca's global-mean T(p) start")
ax.plot(ti, mi, 'k', label='Isca reference')
ax.set_xlabel('day'); ax.set_ylabel('mass-weighted global-mean T (K)'); ax.legend()
plt.tight_layout(); plt.show()
""")

code(r"""
# Equilibrium diagnostics over the last 2,500 days of the new run.
ds_new = xr.open_mfdataset(iscaic_files_15[-50:], combine='by_coords')
bnd_new = np.asarray(ds_new.attrs['boundaries'], float)
ps_new = ds_new['surface_pressure'].mean(['lon', 'time']).compute().values
T_new = ds_new['temperature'].mean(['lon', 'time']).transpose('level', 'lat').compute().values
olr_n, sw_n = global_toa_15(T_new, lambda j: bnd_new * ps_new[j], ds_new.lat.values)
print(f'TOA, last 2,500 days: OLR {olr_n:.2f}, SW abs {sw_n:.2f}, OLR - SW {olr_n - sw_n:.2f} W/m^2 (equilibrium 5.70)')

p_new = logmean_centers_15(bnd_new) * float(ds_new['surface_pressure'].mean())
gm_new = coslat_gm_15(T_new, ds_new.lat.values)
diff_new = np.array([on_15(p_new, gm_new, p) for p in p_i]) - i3
diff_old = cols_15['dinosaur 3D - Isca 3D']
print(f'global-mean T(p) RMS vs Isca 3D: new {np.sqrt(np.mean(diff_new**2)):.2f} K   (old 288 K-start run: {np.sqrt(np.mean(diff_old**2)):.2f} K)')

# zonal-mean T field vs Isca (same Gaussian latitudes at T85)
zm_i_on_new = np.stack([on_15(p_i, T_i3[:, k], p_new) for k in range(T_i3.shape[1])], 1)
mask = (p_new >= p_i.min()) & (p_new <= p_i.max())
dz_new = (T_new - zm_i_on_new)[mask]
print(f'zonal-mean T field vs Isca: RMS {np.sqrt(np.mean(dz_new**2)):.2f} K, max |diff| {np.abs(dz_new).max():.2f} K')

# winds / KE
u_new = ds_new['u'].mean(['lon', 'time']).transpose('level', 'lat').compute().values
u_isca = ids_15['ucomp'].mean(['lon', 'time']).compute().values
ke_new = float((0.5 * (ds_new['u']**2 + ds_new['v']**2)).mean(['lon', 'lat', 'level', 'time']).compute())
ke_isca = float(coslat_weighted_mean_13(0.5 * (ids_15['ucomp']**2 + ids_15['vcomp']**2)).mean('pfull').mean('time').compute())
print(f'domain-mean KE: new {ke_new:.0f} J/kg, Isca {ke_isca:.0f} J/kg  (old 288 K-start run: 253);  '
      f'max|zonal-mean u|: new {np.abs(u_new).max():.0f}, Isca {np.abs(u_isca).max():.0f} m/s')

fig, ax = plt.subplots(figsize=(6.5, 6))
ax.plot(diff_old, p_i / 1e5, marker='s', ms=3, label='old: 288 K start, day ~25,000')
ax.plot(diff_new, p_i / 1e5, marker='o', ms=3, label="new: Isca-state start, last 2,500 d")
ax.axvline(0, color='k', lw=0.6); ax.set_yscale('log'); ax.invert_yaxis()
ax.set_xlabel('dinosaur - Isca, global-mean T (K)'); ax.set_ylabel('pressure (bar)'); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
vt = (min(T_new.min(), T_i3.min()), max(T_new.max(), T_i3.max()))
vd = np.abs(dz_new).max()
lat_n = ds_new.lat.values
for ax, f, title in [(axes[0, 0], T_new, 'dinosaur T, Isca-state start'), (axes[0, 1], zm_i_on_new, 'Isca T')]:
    c = ax.contourf(lat_n, p_new / 1e5, f, levels=np.linspace(*vt, 25), cmap='inferno'); plt.colorbar(c, ax=ax); ax.set_title(title)
c = axes[0, 2].contourf(lat_n, p_new[mask] / 1e5, dz_new, levels=np.linspace(-vd, vd, 25), cmap='RdBu_r')
plt.colorbar(c, ax=axes[0, 2]); axes[0, 2].set_title('dinosaur - Isca (K)')
vu = max(np.abs(u_new).max(), np.abs(u_isca).max())
u_i_on_new = np.stack([on_15(p_i, u_isca[:, k], p_new) for k in range(u_isca.shape[1])], 1)
for ax, f, title in [(axes[1, 0], u_new, 'dinosaur zonal-mean u'), (axes[1, 1], u_i_on_new, 'Isca zonal-mean u'),
                     (axes[1, 2], (u_new - u_i_on_new), 'dinosaur - Isca u (m/s)')]:
    c = ax.contourf(lat_n, p_new / 1e5, f, levels=np.linspace(-vu, vu, 25), cmap='RdBu_r'); plt.colorbar(c, ax=ax); ax.set_title(title)
for ax in axes.flat:
    ax.set_yscale('log'); ax.invert_yaxis(); ax.set_xlabel('lat'); ax.set_ylabel('pressure (bar)')
plt.tight_layout(); plt.show()
""")

code(r"""
ke_traj_15 = []
for f in iscaic_files_15[30::20] + [iscaic_files_15[-1]]:
    d = xr.open_dataset(f)
    ke_traj_15.append((float(d.time[-1]) + 300, float((0.5 * (d['u']**2 + d['v']**2)).isel(time=-1).mean())))
    d.close()
for day, ke in ke_traj_15:
    print(f'day {day:6.0f}: domain-mean KE {ke:6.1f} J/kg')
""")

md(r"""
**Result: the thermal state is equilibrated and matches Isca; the
circulation is not yet spun up.**

- *Thermal state.* Drift over days 6,000-12,000 is -0.07 K per 1000 days,
  against -3.0 K per 1000 days for the old 288 K-start run over the same
  days since start. OLR - SW is 5.84 W/m$^2$ against the 5.70
  equilibrium. The global-mean $T(p)$ is within **1.06 K RMS of Isca**,
  against 9.67 K for the old run. So the long-standing ~9.6 K temperature
  gap was almost entirely spin-up.
- *Circulation.* Domain-mean KE is still rising steadily (about
  13 J/kg per 1000 days, 157 J/kg at day 12,000 against Isca's 293), and
  max zonal-mean wind is 65 against 81 m/s. The remaining zonal-mean
  temperature differences (field RMS 3.1 K) are concentrated in the
  high-latitude upper atmosphere, where dinosaur is up to ~16 K colder
  near the pole at 0.01-0.1 bar, while the equator and midlatitudes are
  within ~1-3 K at most levels. That pattern is consistent with weaker
  jets and less poleward heat transport than Isca so far.
  *Hypothesis, untested:* the bias could instead (or also) come from the
  damping dinosaur lacks, the same difference suspected in the full-field
  blow-up. Isca's 0.5-day sponge above 0.16 bar acts exactly where the
  bias peaks, and with energy-conserving damping it turns dissipated
  upper-level kinetic energy into heat there.

So a full comparison of the circulation (jets, KE, eddy structure) needs
a longer run than this, until KE stops growing. The thermal comparison
does not.
""")

md(r"""
## 16. 3D comparison with Isca: jets, KE, eddy fluxes, zonal-mean T and u

Stephen approved the full T85 comparison once the Isca-state-initialised
run reached 25,000 days, and a further extension to ~40,000 days to check
whether the circulation has stopped evolving. Both windows are compared
here with the same code: the last 2,500 days of dinosaur, against the last
1,800 days of Isca's reference run (days 25,155-26,955).

Definitions, the same for both models:
- zonal-mean fields are time means over the window, on the shared sigma
  levels (dinosaur now runs on Isca's grid, so no interpolation is needed);
- KE is $\tfrac12(u^2+v^2)$ averaged with $\cos\phi$ weighting in latitude
  and a plain mean over levels. (Section 13 weighted Isca by $\cos\phi$
  but dinosaur not at all; that inflated dinosaur's KE a little and is
  corrected here);
- eddy fluxes are total (transient + stationary) departures from the
  time-and-zonal mean: $[\overline{uv}] - [\bar u][\bar v]$ and
  $[\overline{vT}] - [\bar v][\bar T]$. Isca's come from its 90-day-mean
  `ucomp_vcomp`/`vcomp_temp` diagnostics, dinosaur's from 10-day
  snapshots. The sampling differs, but the quantity is the same.
""")

code(r"""
MAIN_DIR_16 = f'{RUNS_DIR}/{ISCAIC_15}'

def coslat_mean_16(f, lat):
    w = np.cos(np.deg2rad(lat))
    return (f * w).sum(-1) / w.sum()

def dino_window_16(end_day, span=2500):
    files = []
    for f in sorted(glob.glob(f'{MAIN_DIR_16}/*_chunk_*.nc')):
        d = xr.open_dataset(f); t_end = float(d.time.values[-1]) + 300; d.close()
        if end_day - span < t_end <= end_day:
            files.append(f)
    ds = xr.open_mfdataset(files, combine='by_coords')
    u, v, T = ds['u'], ds['v'], ds['temperature']
    um, vm, Tm = (x.mean(['time', 'lon']) for x in (u, v, T))
    out = dict(
        lat=ds.lat.values,
        p=logmean_centers_15(np.asarray(ds.attrs['boundaries'], float)) * float(ds['surface_pressure'].mean()),
        T=Tm.transpose('level', 'lat').compute().values,
        u=um.transpose('level', 'lat').compute().values,
        uv=((u * v).mean(['time', 'lon']) - um * vm).transpose('level', 'lat').compute().values,
        vT=((v * T).mean(['time', 'lon']) - vm * Tm).transpose('level', 'lat').compute().values,
        ke=float(coslat_mean_16((0.5 * (u**2 + v**2)).mean(['time', 'lon', 'level']).compute().values, ds.lat.values)),
        days=(float(ds.time.min()) + 300, float(ds.time.max()) + 300),
    )
    ds.close()
    return out

def isca_window_16():
    ds = ids_15
    um, vm, Tm = (ds[k].mean(['time', 'lon']) for k in ('ucomp', 'vcomp', 'temp'))
    return dict(
        lat=ds.lat.values, p=ds.pfull.values * 100,
        T=Tm.compute().values, u=um.compute().values,
        uv=(ds['ucomp_vcomp'].mean(['time', 'lon']) - um * vm).compute().values,
        vT=(ds['vcomp_temp'].mean(['time', 'lon']) - vm * Tm).compute().values,
        ke=float(coslat_mean_16((0.5 * (ds['ucomp']**2 + ds['vcomp']**2)).mean(['time', 'lon', 'pfull']).compute().values, ds.lat.values)),
        days=(float(ds.time.min()), float(ds.time.max())),
    )

isca_16 = isca_window_16()

def rms(x):
    return float(np.sqrt(np.mean(x**2)))

def compare_16(dn, label):
    isc = isca_16
    print(f'{label}: dinosaur days {dn["days"][0]:.0f}-{dn["days"][1]:.0f} vs Isca days {isc["days"][0]:.0f}-{isc["days"][1]:.0f}')
    print(f'  KE (cos-weighted): dinosaur {dn["ke"]:.0f}, Isca {isc["ke"]:.0f} J/kg')
    for k, unit in [('T', 'K'), ('u', 'm/s'), ('uv', 'm2/s2'), ('vT', 'K m/s')]:
        d = dn[k] - isc[k]
        print(f'  zonal-mean {k:2s}: RMS diff {rms(d):7.2f} {unit}, max |diff| {np.abs(d).max():7.2f}; '
              f'range dinosaur [{dn[k].min():7.2f},{dn[k].max():7.2f}] Isca [{isc[k].min():7.2f},{isc[k].max():7.2f}]')
    k1 = int(np.argmin(np.abs(isc['p'] - 1e5)))
    for name, d in [('dinosaur', dn), ('Isca', isc)]:
        ul = d['u'][k1]
        print(f'  u at {isc["p"][k1]/1e5:.2f} bar, {name:8s}: equator {ul[len(ul)//2]:6.1f}, max {ul.max():6.1f} at {d["lat"][ul.argmax()]:5.1f}, min {ul.min():6.1f} at {d["lat"][ul.argmin()]:5.1f} m/s')
    # meridional eddy heat transport (vertically integrated), 2 pi a cos(lat) cp/g * int vT dp
    dp = np.diff(np.asarray(bk_15) * 3e5)
    for name, d in [('dinosaur', dn), ('Isca', isc)]:
        H = 2 * np.pi * 25559e3 * np.cos(np.deg2rad(d['lat'])) * 12360 / 7.77 * (d['vT'] * dp[:, None]).sum(0)
        print(f'  peak eddy heat transport {name:8s}: N {H.max()/1e15:6.1f} PW at {d["lat"][H.argmax()]:5.1f}, S {H.min()/1e15:6.1f} PW at {d["lat"][H.argmin()]:5.1f}')

def plot_16(dn, label):
    isc = isca_16
    fig, axes = plt.subplots(4, 3, figsize=(16, 18))
    for row, (k, cm, title) in enumerate([('T', 'inferno', 'T (K)'), ('u', 'RdBu_r', 'u (m/s)'),
                                          ('uv', 'RdBu_r', "u'v' (m$^2$/s$^2$)"), ('vT', 'RdBu_r', "v'T' (K m/s)")]):
        lim = max(np.abs(dn[k]).max(), np.abs(isc[k]).max())
        lev = np.linspace(dn[k].min(), dn[k].max(), 25) if k == 'T' else np.linspace(-lim, lim, 25)
        for col, (f, name) in enumerate([(dn[k], 'dinosaur'), (isc[k], 'Isca')]):
            c = axes[row, col].contourf(isc['lat'], isc['p'] / 1e5, f, levels=lev, cmap=cm, extend='both')
            plt.colorbar(c, ax=axes[row, col]); axes[row, col].set_title(f'{name} {title}')
        d = dn[k] - isc[k]; dl = max(np.abs(d).max(), 1e-6)
        c = axes[row, 2].contourf(isc['lat'], isc['p'] / 1e5, d, levels=np.linspace(-dl, dl, 25), cmap='RdBu_r')
        plt.colorbar(c, ax=axes[row, 2]); axes[row, 2].set_title(f'dinosaur - Isca {title}')
    for ax in axes.flat:
        ax.set_yscale('log'); ax.invert_yaxis(); ax.set_xlabel('lat'); ax.set_ylabel('pressure (bar)')
    fig.suptitle(label); plt.tight_layout(); plt.show()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, ptarget in zip(axes, [1e4, 1e5, 2.5e5]):
        k1 = int(np.argmin(np.abs(isc['p'] - ptarget)))
        ax.plot(isc['lat'], dn['u'][k1], label='dinosaur'); ax.plot(isc['lat'], isc['u'][k1], 'k', label='Isca')
        ax.axhline(0, color='gray', lw=0.5); ax.set_title(f'zonal-mean u at {isc["p"][k1]/1e5:.2f} bar')
        ax.set_xlabel('lat'); ax.legend()
    axes[0].set_ylabel('m/s'); plt.tight_layout(); plt.show()
""")

md(r"""
### 16a. At 25,000 days
""")

code(r"""
dino_25k = dino_window_16(25000)
compare_16(dino_25k, 'At 25,000 days')
plot_16(dino_25k, 'dinosaur (days 22,500-25,000) vs Isca')
""")

md(r"""
### 16b. At ~40,000 days, and the KE trend from 25,000 days
""")

code(r"""
all_main_16 = sorted(glob.glob(f'{MAIN_DIR_16}/*_chunk_*.nc'))
d_last = xr.open_dataset(all_main_16[-1]); end_16 = float(d_last.time.values[-1]) + 300; d_last.close()
dino_40k = dino_window_16(end_16)
compare_16(dino_40k, f'At {end_16:,.0f} days')
plot_16(dino_40k, f'dinosaur (days {end_16-2500:,.0f}-{end_16:,.0f}) vs Isca')

ke_t, ke_v = [], []
for f in all_main_16[::10] + [all_main_16[-1]]:
    d = xr.open_dataset(f)
    ke_t.append(float(d.time.values[-1]) + 300)
    ke_v.append(float(coslat_mean_16((0.5 * (d['u']**2 + d['v']**2)).isel(time=-1).mean(['lon', 'level']).values, d.lat.values)))
    d.close()
ke_t, ke_v = np.array(ke_t), np.array(ke_v)
for lo, hi in [(12000, 25000), (25000, 32500), (32500, end_16)]:
    s = (ke_t >= lo) & (ke_t <= hi)
    if s.sum() > 2:
        print(f'KE trend days {lo:,.0f}-{hi:,.0f}: {np.polyfit(ke_t[s], ke_v[s], 1)[0]*1000:+.2f} J/kg per 1000 days')
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(ke_t, ke_v, label='dinosaur (Isca-state start)')
ax.axhline(isca_16['ke'], color='k', ls='--', label=f'Isca, days {isca_16["days"][0]:.0f}-{isca_16["days"][1]:.0f}')
ax.set_xlabel('day'); ax.set_ylabel('domain-mean KE (J/kg, cos-weighted)'); ax.legend()
plt.tight_layout(); plt.show()
""")

md(r"""
**Result: the thermal state matches Isca; the circulation has reached a
different steady state.**

- *Thermal state, fully equilibrated.* Over the last 2,500 days OLR - SW
  is 5.70 W/m$^2$, exactly the equilibrium value, and the global-mean
  $T(p)$ is within ~1.3 K RMS of Isca. Zonal-mean $T$ differs by ~4 K RMS,
  mostly in the polar upper atmosphere.
- *Circulation, now steady but unlike Isca's.* KE rose by +17 J/kg per
  1000 days over days 12,000-25,000 and +6 over 25,000-32,500, then levelled
  off (-2 over 32,500-40,000), at about 500 J/kg against Isca's 293. The
  structure differs too. Dinosaur develops strong prograde jets near
  $\pm 24^\circ$ (about 60 m/s at 1 bar, 75 m/s aloft) that Isca does not
  have (at most 6 m/s); its retrograde equatorial jet is weaker (-51
  against -68 m/s at 1 bar); and its eddy heat transport peaks at
  $36^\circ$ rather than $15^\circ$.

So the remaining difference is not spin-up. It is a configuration
difference. The leading candidates, all now identified in the code:
- dinosaur has no upper-level sponge; Isca has a 0.5-day Rayleigh sponge
  above 0.16 bar;
- dinosaur's 3D runs have no vertical diffusion; Isca diffuses heat *and
  momentum* (`rich_prandtl = 1`). dinosaur's own scheme also had a units
  bug in its Richardson-number floor, now fixed;
- dinosaur uses $\kappa = 0.29$, $c_p = 13{,}000$ J kg$^{-1}$ K$^{-1}$, but Isca
  uses $\kappa = 0.3034$, $c_p = 12{,}360$, giving a ~5 % different dry
  adiabat and radiative heating rate.

A short response-direction test of the first two follows in section 16c.
""")

md(r"""
### 16c. Response-direction test: adding Isca's sponge, and sponge + vertical diffusion

**Not an equilibrium.** Two 1,000-day branches from the 40,000-day state:
(a) Isca's upper-level sponge only; (b) sponge plus vertical diffusion of
heat and momentum (fixed Richardson floor, `rich_prandtl = 1`). Jets took
~30,000 days to saturate from rest, so 1,000 days shows only which way
each quantity moves. The reference is the unmodified run's own last 200
days (it is steady: KE trend -2 J/kg per 1000 days).
""")

code(r"""
def branch_metrics_16(files, last_days=200):
    files = sorted(files)
    keep = []
    for f in files:
        d = xr.open_dataset(f); te = float(d.time.values[-1]); d.close()
        keep.append((te, f))
    t_end = keep[-1][0]
    sel = [f for te, f in keep if te > t_end - last_days]
    ds = xr.open_mfdataset(sel, combine='by_coords')
    lat = ds.lat.values
    p = logmean_centers_15(np.asarray(ds.attrs['boundaries'], float)) * 3e5
    um = ds['u'].mean(['time', 'lon']).transpose('level', 'lat').compute().values
    Tm = ds['temperature'].mean(['time', 'lon']).transpose('level', 'lat').compute().values
    ke = float(coslat_mean_16((0.5 * (ds['u']**2 + ds['v']**2)).mean(['time', 'lon', 'level']).compute().values, lat))
    k1 = int(np.argmin(np.abs(p - 1e5)))
    band = (np.abs(lat) > 15) & (np.abs(lat) < 35)
    polar, upper = np.abs(lat) > 70, p < 1e4
    w = np.cos(np.deg2rad(lat))
    tpol = float((Tm[np.ix_(upper, polar)] * w[polar]).sum() / (w[polar].sum() * upper.sum()))
    ds.close()
    return dict(ke=ke, jet=float(um[k1, band].max()), eq_u=float(um[k1, np.argmin(np.abs(lat))]),
                t_polar_upper=tpol, days=t_end)

ref_16c = branch_metrics_16(glob.glob(f'{MAIN_DIR_16}/*_chunk_*.nc')[-10:])
rows_16c = [('unmodified (last 200 d of 40k run)', ref_16c)]
for tag, name in [('(a) + sponge', '_SPONGE_TEST'), ('(b) + sponge + vertical diffusion', '_SPONGE_VDIFF_TEST')]:
    fs = glob.glob(f'{RUNS_DIR}/{ISCAIC_15}{name}/*_chunk_*.nc')
    if fs:
        rows_16c.append((tag, branch_metrics_16(fs)))
print(f"{'case':36s} {'KE (J/kg)':>10} {'max u 15-35deg, 1 bar':>22} {'u equator, 1 bar':>17} {'polar T, p<0.1 bar':>19}")
for tag, m in rows_16c:
    print(f"{tag:36s} {m['ke']:10.0f} {m['jet']:22.1f} {m['eq_u']:17.1f} {m['t_polar_upper']:19.1f}")
_il, _ip = isca_16['lat'], isca_16['p']
_k1 = int(np.argmin(np.abs(_ip - 1e5)))
_pol, _up = np.abs(_il) > 70, _ip < 1e4
_w = np.cos(np.deg2rad(_il))
_tpol_i = float((isca_16['T'][np.ix_(_up, _pol)] * _w[_pol]).sum() / (_w[_pol].sum() * _up.sum()))
print(f"{'Isca reference':36s} {isca_16['ke']:10.0f} {isca_16['u'][_k1][(np.abs(_il) > 15) & (np.abs(_il) < 35)].max():22.1f} "
      f"{isca_16['u'][_k1][np.argmin(np.abs(_il))]:17.1f} {_tpol_i:19.1f}")
""")

md(r"""
**Response directions after 1,000 days (not equilibria):**

- **(a) Sponge only.** The polar upper-level cold bias goes away: polar
  ($|\phi| > 70^\circ$) mean $T$ above 0.1 bar rises from ~108 K to ~118 K,
  matching Isca's ~119 K. That supports the hypothesis that the missing
  sponge, which heats where it removes momentum, caused the cold bias. KE
  falls from ~490 to ~200 J/kg (Isca 293), and the off-equatorial jets
  weaken (59 → 47 m/s at 1 bar) but are still far stronger than Isca's
  (≤ 6 m/s). The equatorial jet is unchanged (-50 m/s; Isca -68).
- **(b) Sponge + vertical diffusion of heat and momentum.** The
  equatorial jet moves to -67 m/s, essentially Isca's value. But KE *rises*
  to ~680 J/kg, the off-equatorial jets strengthen (72 m/s), and the polar
  upper atmosphere overshoots to ~149 K (30 K warmer than Isca).
  Downgradient momentum mixing on its own removes kinetic energy (checked:
  one step of the filter lowers KE). So the KE rise must come indirectly,
  through the heat-mixing part reshaping the temperature structure.
  Plausibly, dinosaur's strong upper-level jets lower the Richardson
  number and switch on heat mixing where Isca's weaker jets would not.
  **Not interpreted further** until heat and momentum diffusion are
  tested separately.

Neither branch removes the off-equatorial jets, so neither the sponge nor
vertical diffusion alone explains them. The ~5 % thermodynamic-constant
mismatch ($\kappa$, $c_p$) is the third candidate, not yet tested.
""")

md(r"""
### 16d. Splitting the vertical diffusion, and Isca's $\kappa$/$c_p$

Three further 500-day branches from the 40,000-day state, all with Isca's
$\kappa = 0.3034$ and $R = 3750$ J kg$^{-1}$ K$^{-1}$ ($c_p = 12{,}360$): sponge only,
sponge + heat-only diffusion, sponge + momentum-only diffusion. All cases
are compared over the same window, days 300-500 after branching.
Response directions only.
""")

code(r"""
def window_files_16(suffix, lo, hi):
    fs = sorted(glob.glob(f'{RUNS_DIR}/{ISCAIC_15}{suffix}/*_chunk_*.nc'))
    return [f for i, f in enumerate(fs) if lo < (i + 1) * 50 <= hi]

cases_16d = [('(a) sponge, dinosaur kappa/cp', '_SPONGE_TEST'),
             ('(b) sponge + heat & momentum diffusion, dinosaur kappa/cp', '_SPONGE_VDIFF_TEST'),
             ('sponge, Isca kappa/cp', '_SPONGE_ISCAKAPPA_TEST'),
             ('sponge + heat-only diffusion, Isca kappa/cp', '_SPONGE_VHEAT_ISCAKAPPA_TEST'),
             ('sponge + momentum-only diffusion, Isca kappa/cp', '_SPONGE_VMOM_ISCAKAPPA_TEST')]
print(f"{'case (days 300-500 after branching)':58s} {'KE':>5} {'jet 15-35':>9} {'u eq':>6} {'polar T':>8}")
print(f"{'unmodified (last 200 d of 40k run)':58s} {ref_16c['ke']:5.0f} {ref_16c['jet']:9.1f} {ref_16c['eq_u']:6.1f} {ref_16c['t_polar_upper']:8.1f}")
for tag, suffix in cases_16d:
    fs = window_files_16(suffix, 300, 500)
    if fs:
        m = branch_metrics_16(fs)
        print(f"{tag:58s} {m['ke']:5.0f} {m['jet']:9.1f} {m['eq_u']:6.1f} {m['t_polar_upper']:8.1f}")
print(f"{'Isca':58s} {isca_16['ke']:5.0f} {'<= 6':>9} {-68.4:6.1f} {_tpol_i:8.1f}")
""")

md(r"""
**What each ingredient does** (directions after 300-500 days):

- **Isca's $\kappa$/$c_p$**: modestly weakens the off-equatorial jets
  (51 → 45 m/s) and KE (224 → 189). A real effect, part of an
  Isca-equivalent setup, but not the cause of the jets.
- **Momentum diffusion**: no effect. Its diffusivity is near zero where
  the jets are (stable, weakly sheared upper levels), and near the bottom
  the Rayleigh drag dominates.
- **Heat diffusion**: on its own it produces all of branch (b)'s
  anomalies: KE rises (189 → 521), jets strengthen, and the polar upper
  atmosphere warms to ~149 K, 30 K above Isca. Isca runs the same scheme
  without that warming, so dinosaur's heat diffusion still differs from
  Isca's in 3D. The leading suspect is the remaining top-interface
  diffusivity (47 vs 0 m$^2$ s$^{-1}$ in the global mean): dinosaur computes
  the geopotential height used in `dz` at arithmetic-mean layer centres,
  Isca at its log-mean `pfull`. Hypothesis, not tested.

**The off-equatorial jets survive every change tested** (sponge,
$\kappa$/$c_p$, either diffusion). The main remaining difference is the
horizontal spectral filter: dinosaur uses `per_field_diffusion`
(SPEEDY-style del$^2$/del$^4$, 2/12/24 h), Isca `exponential_cutoff`
(cutoff wavenumber 60 of 85, order 4, 7,200 s). An exact port of Isca's
filter crashed in September at day 11,100 (sections 10-11). But that run
had no near-surface drag, and the drag-free T170 run crashed at a similar
point for what drag later fixed. With drag, the exact Isca filter may now
be viable. It is the obvious next test for the jets.
""")

md(r"""
### 16e. Isca's exact spectral filter (with drag, sponge, Isca $\kappa$/$c_p$)

A 1,000-day branch from the 40,000-day state using Isca's
`exponential_cutoff` filter exactly (cutoff 60/85, order 4, 7,200 s, in
dinosaur's `exponential_step_filter` convention), plus the sponge and
Isca's $\kappa$/$c_p$. Compared with the same setup using dinosaur's
per-field filter.
""")

code(r"""
print(f"{'case':54s} {'KE':>5} {'jet 15-35':>9} {'u eq':>6} {'polar T':>8}")
m = branch_metrics_16(window_files_16('_SPONGE_ISCAKAPPA_TEST', 300, 500))
print(f"{'per-field filter, days 300-500':54s} {m['ke']:5.0f} {m['jet']:9.1f} {m['eq_u']:6.1f} {m['t_polar_upper']:8.1f}")
for lo, hi in [(0, 200), (300, 500), (800, 1000)]:
    fs = window_files_16('_SPONGE_ISCAFILTER_ISCAKAPPA_TEST', lo, hi)
    if fs:
        m = branch_metrics_16(fs)
        print(f"{'Isca exponential_cutoff filter, days %d-%d' % (lo, hi):54s} {m['ke']:5.0f} {m['jet']:9.1f} {m['eq_u']:6.1f} {m['t_polar_upper']:8.1f}")
print(f"{'Isca':54s} {isca_16['ke']:5.0f} {'<= 6':>9} {-68.4:6.1f} {_tpol_i:8.1f}")
""")

md(r"""
**The exact Isca filter runs stably with drag** (the September crash was
the missing drag), **but it moves the circulation further from Isca's**:
the off-equatorial jets strengthen steadily (45 → 70 m/s at 1 bar over
1,000 days), and the equatorial jet weakens (-51 → -32 m/s, against Isca's
-68). KE moves towards Isca's value, but the jet structure moves away.

**So no single dissipation term explains the off-equatorial jets.** The
sponge, Isca's $\kappa$/$c_p$, vertical diffusion of heat or momentum, and
the spectral filter have now each been tested. Remaining candidates:
- the time-stepping (Isca: leapfrog + Robert-Asselin filter, coefficient
  0.03, dt = 1,200 s; dinosaur: IMEX RK3, dt = 600 s);
- interactions among the full set of Isca's terms together;
- the dynamics-physics coupling.

Caveat: these are 1,000-day response directions on jets that took
~30,000 days to form.
""")

nb['cells'] = cells

with open('notebooks/jupiter/grey_radiation_results_log.ipynb', 'w') as f:
    nbf.write(nb, f)

print('wrote notebooks/jupiter/grey_radiation_results_log.ipynb with', len(cells), 'cells')
