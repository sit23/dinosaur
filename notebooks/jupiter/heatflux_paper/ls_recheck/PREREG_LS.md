# Pre-registration: like-for-like Lian & Showman (2008) dinosaur-vs-Isca eddy-KE check (D52, DRAFT 2026-11-23)

## Question
Does dinosaur reproduce Isca's EDDY kinetic energy (not just the mean flow) in the dry Jupiter-like L&S Newtonian-relaxation setup? If dinosaur's eddy KE is again ~3× low with the paper's high-wavenumber filter but matches with an Isca-matched filter (D3), the high-wavenumber filter is responsible. If D3 also fails, the core or time scheme is responsible (D1 vs D2 splits the core). NB a match in L&S would NOT by itself clear the grey-radiation setup: Isca's own high-wavenumber filter differs between the two experiments (L&S: resolution-dependent ∇⁸ on all n; drag_full: exponential cutoff above n = 60).

## Members (single runs; GPU nondeterminism means no exact reproducibility)
- Setup: L&S mode B (dTy 2.6 K, ka 40 d, ks 400 d, no drag, σb 0.8, p_forcing_top 10 bar, 25 bar, real Jupiter R/Ω/g/κ). Mode B was the summer's eddy-active case with the best mean-flow match.
- Resolution T85 (Isca T170 costs ~242 s/day on 32 cores; T85 ~50 s/day on 16).
- Isca: from scratch, 1,500 d, the summer setup (the same uncommitted hs_forcing diff, uneven_sigma 60 levels, ∇⁸ damping_coeff 1.157e-4 s⁻¹, dt 300 s). Run on maths-hosts.
- dinosaur D1 (paper config): hybrid core, per-field high-wavenumber filter (the paper defaults), float32 + t00_offset, vertical levels = Isca's uneven_sigma 60-level boundaries (matched). From scratch, 1,500 d.
- dinosaur D2 (summer config): sigma core, the same filter, the same matched levels (isolates the core).
- dinosaur D3 (PRIMARY, Isca-matched high-wavenumber filter): D1 but with Isca's L&S damping (damping_option resolution_dependent, order 4 (∇⁸), coeff 1.157e-4 s⁻¹ at the truncation, applied to vor, div, T) instead of the per-field filter. Normalisation to be matched to Isca's spectral_damping.F90 and checked on CPU before launch. Watch the first chunks for a runaway.
- Energy: Isca do_energy_correction = default .true. (uniform return), so D1–D3 use option A (--keheat --keheat_uniform) + t00_offset.
- Levels: dinosaur boundaries taken directly from the summer Isca L&S output `bk` (60 levels), not re-implemented.
- Mode B parameters copied from the summer T170 mode B Isca script. The new Isca input.nml is diffed against the summer T170 mode B one (only resolution, dt and diagnostics may differ). The dinosaur driver is checked against the summer settings.
- Isca build: the summer executable no longer exists. Build in a SEPARATE worktree at 63e2f3b with the hs_forcing diff stored in git_hash_used.txt, into its own GFDL_WORK (not the shared ~/Isca tree).

## Outputs (identical analysis window: days 1,000–1,500)
- Isca: 10-d time means with ucomp, vcomp, temp, ucomp_sq, vcomp_sq, ucomp_vcomp, vcomp_temp (all averaged every step), plus a separate 5-DAY INSTANTANEOUS file (ps, ucomp, vcomp, temp) for the whole run.
- dinosaur: 5-day instantaneous snapshots for the whole run (one constant cadence).

## Metrics (averaging order as GR-12: total = time-mean of u², mean-flow = KE of the time-mean flow). Report BOTH the GR-12-style unweighted level mean (by index) and a mass-weighted (dσ·ps) version, both cos-lat weighted; also by level and latitude
- Total KE = time-mean of 0.5(u²+v²) (Isca ucomp_sq/vcomp_sq; dino snapshots). Validated by Isca's own daily snapshots (oracle: they must agree within 2 %).
- Mean-flow KE = 0.5(ū²+v̄²) from the window time means. Eddy KE = total − mean-flow.
- Transient EKE at 1 bar by latitude and zonal-wavenumber band; eddy momentum flux [u'v'] (Isca every-step ucomp_vcomp − ūv̄); zonal-mean u (jets).
- Equilibration: KE trend over the last 500 d < 3 %/500 d, otherwise flagged.
## Gate (decided now)
- Existing dinosaur mode B: eddy KE fraction 1.5 % at T85 and T170 (last 500 d, unweighted level mean), eddy KE 6.5 J/kg at T85. So T85 is eddy-active, but weakly.
- GATE: if Isca's T85 eddy KE fraction from its instantaneous file over days 300–400 is < 1 % (or its eddy KE < 1 J/kg), stop and switch to T170 before spending more.
## Criteria (decided now)
- MATCH: dino eddy KE within ±25 % of Isca's AND the mean-flow KE within ±25 %.
- DEFICIT: dino eddy KE < 0.6 × Isca's (as grey radiation's ×0.3 would be).
- In between: partial; report it.
- Control/null: Isca daily snapshots vs every-step u² (method oracle); D1 vs D2 isolates the core.
