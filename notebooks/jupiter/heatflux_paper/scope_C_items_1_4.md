# Scoping (C) items 4 (pole-row spike) and 1 (top layer), 2026-11-17

## Item 4: pole-row EKE spike
Evidence (polerow_spectrum.py, polerow_bursts.py; CPU only):
- **Persistent, not bursty.**
  - T85 −8 sweep, days 7,010–10,000: pole-row EKE at 1 bar has median 32 J/kg and is > 10 J/kg 90 % of the time. Two rows in, the mean is 4.0. SH is the same (37).
  - 0 fix+keheat: median 7.9, mean 23, with occasional bursts to 1,200.
- **Confined to the pole-most Gaussian row at both resolutions.**
  - T85 (88.9°): 30–40 against 4 two rows in.
  - T170 −8 (89.5°): u variance 36, then 11 at 88.8°, then a smooth decline (8.4, 7.6, 5.8 ...).
  - So it shrinks with the grid. That is numerical, not a physical polar-cap structure.
- **Vorticity is smooth across the same rows** (T170: 3.2e-10, 4.1e-10, 3.1e-10 ...). The u, v spike has no counterpart in ζ.
  - It is all zonal wavenumbers m = 1–2, which is how a near-pole feature appears in u, v.
  - Most likely it is the 1/cos φ in u = (u cos φ)/cos φ amplifying a small m = 1 error at the last row (×52 at T85, ×115 at T170).
- **Open question:** does it feed back on the dynamics? The model's KE (Bernoulli) term uses the same division, or is it only in the saved u, v?

Cheap tests (~0.5 day CPU plus ~2 GPU-h):
1. From a checkpoint, compare the model's pole-row u, v with u, v inverted from ζ and δ on a local polar-stereographic grid. If they disagree only on the last row, the saved u, v (and every EKE diagnostic) is affected there.
2. Check whether the divergence tendency (the ∇²KE term) shows a pole-row spike at one step: tendency_by_term.py already splits terms.
3. Only if (2) shows a spike: a 500-d branch with a pole-row treatment, comparing polar-cap EKE (70–85°) and the vortex census against the fix+keheat branch.

Likely fix:
- If diagnostic only: exclude pole rows from all EKE diagnostics (already done for the census) and build polar maps of ζ (and u, v from ζ) on a polar-stereographic grid. The tracker needs that grid anyway.
- If dynamical: compute KE from cos-weighted fields with a regularised 1/cos² at the last row, or add scale-selective damping of the high-n, low-m modes.
- Time: 0.5–1 day for diagnosis. 1–2 days more if a dynamical fix is needed, plus a 2k-d branch (~2 GPU-h at the current speed).

## Item 1: thick top layer
Known (jet_discrepancy.md, theta_consistency.py):
- The uneven_sigma top layer is 8.4× thicker than the next, and dinosaur's T equation is not θ-consistent there.
- It causes the Isca-IC start-up collapse at the pole row, and the equilibrium top-level polar zigzag (113/137 K vs Isca 132/126).
- Isca uses the same levels but the Simmons–Burridge (1981) discretisation with log-mean full levels and, at the p = 0 top, α₁ = 1 with p_full(1) = p_half(2)/e (Isca's actual top, checked in press_and_geopot.F90 2026-11-18: α₁ = 1 with p_full(1) = p_half(2)/e, i.e. ln_top_level_factor = −1; NOT ln 2).

Cheap test:
- theta_consistency.py on a checkpoint, before and after changing the top-level α and full-level definition. Isca's IC must survive 50 d.
- Then a 2k-d branch from the 0 fix+keheat state, comparing top-level polar T and the 1-bar polar metrics.

Likely fix: SB81-consistent top level in dinosaur's sigma-coordinate geopotential and the ω/α terms. The same levels are kept, so checkpoints still work.

Time: 1–2 days of code and tests, plus ~2 GPU-h.

Impact on the paper: the top level sits in the sponge, so the 1-bar polar observables are probably second-order. Branching from existing states avoids the IC collapse. **It could be deferred**, but it touches the validation (the top-level T difference from Isca).

## Recommendation
- Do item 4's diagnosis (tests 1–2) before any long rerun: it decides whether the polar EKE observables are trustworthy.
- Item 1 can follow, or run in parallel on CPU, and is a candidate for deferral.
