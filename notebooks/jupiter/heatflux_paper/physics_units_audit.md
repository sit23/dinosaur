# Units audit of the ported physics (2026-11-06)

Prompted by the vertical-diffusion bug (Isca's SI shear floor 1e-4 m²/s²
applied to nondimensional winds; fixed in 527219d, regression test bd19471).
Question: are there other dimensional constants applied to nondimensional
fields? No speculative fixes made.

| module | constants checked | verdict |
|---|---|---|
| `grey_radiation.py` | p0, solar constant, internal flux, Stefan-Boltzmann: all via `nondimensionalize`; optical depths, exponents, albedos, back-scatter: dimensionless | clean |
| `dry_convection.py` | tau via `nondimensionalize`; gamma, kappa dimensionless | clean |
| `rayleigh_bottom_drag.py` | kf via `nondimensionalize`; sigma_b, rc dimensionless; heating uses nondim Cp | clean |
| sponge (side-test driver) | profile compares Pa with Pa; rate via the drag class | clean |
| `vertical_diffusion.py` | `_SMALL` (fixed); Ri_crit dimensionless; tau via `nondimensionalize` in the 3D filter and column model | fixed |
| `jupiter_gcm_utils.py` | `filter_tau = 0.0087504` (exponential filter) | **suspicious**: a nondimensional time copied from dinosaur's Earth demos; physically 43 s at small Jupiter, 25 s at real Jupiter. Only used by the `exponential` filter (old exp-cutoff runs, scaling pilot), not by the per-field filter of the main runs. |

## Not a units bug, but matters for the Isca validation

All small-Jupiter dinosaur runs (column and 3D) take dinosaur's branch
defaults for the thermodynamic constants: kappa = 0.29, R = 3,770, cp =
13,000 J kg⁻¹ K⁻¹. Isca's reference uses kappa = 0.3034, rdgas = 3,750,
so cp = 12,360. Dinosaur therefore has a ~5 % shallower dry adiabat and
~5 % slower radiative heating rates (heating = flux divergence / cp). This
was noted in September as irrelevant to the radiation-only *equilibrium*,
which doesn't depend on cp. It is relevant to convection and the 3D
circulation. Matching it is a one-line change (`from_si(...,
ideal_gas_constant_si=3750 J/kg/K, kappa_si=0.3034)`) and should be part of
the "Isca-equivalent" configuration.
