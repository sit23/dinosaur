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
# Jupiter GCM results log — grey-radiation (Phase 2)

Phase 2 of `WEEK_PLAN_2026-08-28.md`: the Schneider & Liu (2009) grey-gas
two-stream radiation + dry convective adjustment Jupiter GCM
(`dinosaur/grey_radiation.py`/`dry_convection.py`, ported earlier in this
project's history, verified against the Fortran source with no bugs found
during this phase's prep work), compared between `dinosaur` and Isca.
Follows `results_log.ipynb`'s Phase 1 (Lian-Showman relaxation forcing)
comparison — new notebook since that one's already substantial (17
sections) and this is a natural phase boundary.

**Contents**
1. Reduced-radius parameters and the `Scale` gotcha
2. dinosaur T85 smoke test (20 days)
3. dinosaur T85 full run: 1000 days, then extended to 3000 (KE hadn't
   plateaued)
4. Isca: smoke test failed, documented, not resolved
5. Open questions / next steps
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

tmin_idx = np.unravel_index(np.argmin(t_last.values), t_last.values.shape)
k = tmin_idx[0]
print(f"coldest point at p={p_bar[k]:.3f} bar, lat={lat[tmin_idx[1]]:.1f}, T={float(t_last.values[tmin_idx]):.1f}K")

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
## 5. Open questions / next steps

- **dinosaur's grey-radiation baseline is usable but not fully
  equilibrated.** 3000 days shows smooth, physically sensible structure
  (weak winds, a real radiative cold-trap layer near 1.4 bar) but KE is
  still climbing with an accelerating, not decelerating, growth rate —
  genuinely unresolved whether this saturates soon or keeps growing for
  much longer, the way Phase 1's mode-B/C Lian-Showman cases took
  hundreds of days to develop. Worth a longer run later if time allows,
  but not blocking Phase 3's *relative* comparison.
- **Isca-side Phase 2 validation failed and is unresolved** — crashes in
  `matrix_invert.f90` before the first timestep, cause not identified
  (vertical grid ruled out via the one-retry rule). A real, open bug for
  a future session with more time to debug Isca's Fortran, not something
  to keep chasing during this autonomous week.
- **No dinosaur-vs-Isca structural comparison for Phase 2** (unlike
  Phase 1's sections 13/14/16) — Isca-side data doesn't exist yet.
  Revisit if the Isca crash gets resolved later.
- **Next**: Phase 3 (`WEEK_PLAN_2026-08-28.md`) — generalize
  `GiantPlanetGreyRadiation.flux_heat_gp` from scalar to latitude-
  dependent, define constant-vs-polar-enhanced profiles per the poster,
  and run the actual science comparison in `dinosaur` alone (as the plan
  always intended — Isca was never going to be used for Phase 3's
  parameter sweep regardless of Phase 2's Isca-side outcome).
""")

nb['cells'] = cells

with open('notebooks/jupiter/grey_radiation_results_log.ipynb', 'w') as f:
    nbf.write(nb, f)

print('wrote notebooks/jupiter/grey_radiation_results_log.ipynb with', len(cells), 'cells')
