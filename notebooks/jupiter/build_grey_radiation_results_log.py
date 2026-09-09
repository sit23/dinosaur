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
**Not yet analyzed here** -- the actual dinosaur-side write-up (KE/OLR
equilibration trajectory, Eady growth rate via `eady_diagnostics.py`,
zonal-mean u structure at equilibrium, and a direct dinosaur-vs-Isca
comparison against the archived/verified data above, answering items 2 and
3 from Stephen's notes) is a follow-up once both matched-config runs have
completed and been checked. `del_flux=0.0` finished this session (all
25,000 days, ~10.1 hours); `del_flux=-8.0` is running now.
""")

nb['cells'] = cells

with open('notebooks/jupiter/grey_radiation_results_log.ipynb', 'w') as f:
    nbf.write(nb, f)

print('wrote notebooks/jupiter/grey_radiation_results_log.ipynb with', len(cells), 'cells')
