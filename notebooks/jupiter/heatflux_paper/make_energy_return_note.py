from docx import Document; from docx.shared import Pt
d = Document(); d.styles['Normal'].font.name = 'Calibri'; d.styles['Normal'].font.size = Pt(10.5)
d.add_heading('Where dinosaur returns removed kinetic energy as heat (for D47)', 1)
d.add_paragraph('worker-greyrad, 20 Nov 2026. Checked in the code: dinosaur rayleigh_bottom_drag.py and run_t85_smallJ_validated.py; Isca damping_driver.f90, rayleigh_bottom_drag.F90, spectral_dynamics.F90, and the drag_full run0150 input.nml.')
d.add_heading('(a) Sponge, bottom drag and hyperdiffusion', 2)
t = d.add_table(rows=1, cols=3); t.style = 'Light Grid Accent 1'
for c, h in zip(t.rows[0].cells, ['Damping', 'dinosaur (all runs, all options A/B/C)', 'Isca drag_full']): c.text = h
for r in [('Upper sponge (p < 0.16 bar, 0.5 d)', 'LOCAL: heating = k(p)(u²+v²)/cp at each point and level (IscaRayleighSponge, do_energy_conserv_ray=True)', 'LOCAL: damping_driver do_conserve_energy=.true., tdt = −(u·du+v·dv)/cp per point/level'),
          ('Bottom drag (σ > 0.85, 10 d)', 'LOCAL: the same formula (RayleighBottomDrag, do_energy_conserv_ray=True)', 'LOCAL: rayleigh_bottom_drag do_energy_conserv_ray=.true.'),
          ('High-wavenumber hyperdiffusion (the "filter")', 'A: global UNIFORM; B (keheat): LOCAL; C: not returned', 'Global UNIFORM: the spectral damping has no local heating; its loss is caught by the energy fixer do_energy_correction (default .true.), which adds one uniform T increment')]:
    cells = t.add_row().cells
    for c, v in zip(cells, r): c.text = v
for s in ['So the sponge and bottom drag already heat where they damp, in dinosaur exactly as in Isca, and in every run so far, including all of A/B/C and the old sigma runs. They were never part of the A/B/C choice.',
          'A/B/C concerns ONLY the hyperdiffusion loss. Here Isca is uniform (option A). keheat (B) is the "where it is removed" version: it heats each grid point and level by the KE the hyperdiffusion removed there.',
          'So "return heat where it is removed" for all three dampings means B (keheat). "Do exactly what Isca does" means A. These are different choices for the hyperdiffusion only.',
          'Measured (hybrid core, KE of the time-mean flow): A 10.47, B 12.29, C 10.45 J/kg, Isca 8.09. B adds 1.8 J/kg, which (untested hypothesis) is where the heat goes. Small difference: dinosaur uses the exact continuous-time heating; Isca adds a leapfrog-specific half-step correction (0.5·dt·du).']:
    d.add_paragraph(s, style='List Bullet')
d.add_heading('(b) What "filter" meant', 2)
d.add_paragraph('Always the HIGH-WAVENUMBER filter, never the sponge. That means the per-field hyperdiffusion (∇⁴ on vorticity, divergence and temperature, e-folding 12 h / 2 h / 24 h at the truncation wavenumber). '
                '"keheat", "filter sensitivity", "edge filter", the filter energy sink, and "--isca_filter" (Isca\'s exponential_cutoff spectral damping, n > 60, 2 h) all refer to that. The sponge was always called the sponge, and it was never changed.')
d.add_heading('Status', 2)
d.add_paragraph('Production sweep NOT started; waiting to talk with you (D47). GPU idle.')
d.save('heatflux_paper/energy_return_note_D47.docx'); print('ok')
