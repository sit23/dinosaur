# Float32 deadband in the global-mean temperature (found 2026-11-16, branch greyrad-keheat)

## Finding
- The state is float32. temperature_variation is stored relative to ref_temps (jgu.initial_state, 288 K-type reference).
  - So the l=0 coefficient per level is large: about −556 nondim, i.e. the nodal-mean T_var is −54 to −175 K.
  - Its float32 spacing (ulp) is 1.5e-5 to 6e-5 K.
- test_t00_deadband.py, run from the T85 −8 sweep checkpoint with the validated config (all forcings, sponge, filters, dt = 5 min): **T00 changed on 0 of 100 steps at all 40 levels.**
  - The per-level global-mean tendency is 0.001–0.2 ulp per step, so it rounds to zero every step.
  - The global-mean T(p) is frozen. Only tendencies above 0.5 ulp per step (0.03–0.5 W/m² per layer; 7.1 W/m² summed over the column) can change it.
  - At this snapshot the frozen net tendency is −0.8 W/m² for the column, up to −0.21 W/m² per layer.
- So the equilibrium mean T(p) is where the spin-up stalled when tendencies fell below the deadband, not where heating balances.
  - Likely contributors: the constant 0.15–0.2 W/m² "numerical sink", part of the 0.57 K T(p) RMS vs Isca, and AHT direct vs implied. Hypotheses only; not yet tested.
- The KE-to-heat filter (test_keheat_filter.py) shows the same problem directly. The exact heat field conserves KE to 1e-7, but only 4.5e-6 of the global-mean heat survives the float32 add, because the increment is 0.01–0.25 ulp.
- The T170 runs (same config) have the same deadband.

## Ruled out
- --ref_t icgm, i.e. ref_temps near the actual profile: blew up from the Isca IC (jet_discrepancy.md:252). It also changes the semi-implicit operator.
- float64 on the A40: FP64 runs at 1/32 rate.

## Proposed fix (not implemented)
Store T_var relative to a per-level constant C (the current equilibrium mean, l=0 only), but keep the semi-implicit operator L and ref_temps unchanged. Wrap the equations as follows:
- explicit'(x) = F(x + C)
- implicit'(x) = L(x + C)
- implicit_inverse'(y, γ) = inv(y, γ) + [inv(C, γ) − C], where the bracket is a constant precomputed in float64.

Converting a checkpoint is one subtraction. The dynamics are unchanged apart from rounding. Then T00 is small and its ulp is about 1e-8 to 1e-9.

Test: rerun test_t00_deadband (T00 should change most steps). Then run a ~2k-d branch from the −8 and 0 equilibria, and check the T(p) drift, the TOA/energy closure and the AHT mismatch. The KE-to-heat term then moves inside the RK step as an explicit forcing.
