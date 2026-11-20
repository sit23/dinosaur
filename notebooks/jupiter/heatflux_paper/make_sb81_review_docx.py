"""Word review note for Stephen: SB81 revalidation + energy-return tests (paper-config decision). Run from notebooks/jupiter."""
import glob, numpy as np, xarray as xr, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from docx import Document; from docx.shared import Cm, Pt
S = '/disca/share/sit204/dinosaur_runs'
ISCA = '/home/links/sit204/isca_data_drag_full/small_giant_planet_t85_low_diss_consv_energy_drag_full_del_flux_0.0'
RUNS = [('Sigma core, no return', f'{S}/smallJ_t85_validated_t00off_del_flux_0_br', 1000, '#2a78d6'),
        ('Hybrid, no return', f'{S}/smallJ_t85_validated_t00off_sb81_gmIC_del_flux_0_nokh', 1800, '#eb6834'),
        ('Hybrid, uniform return (A)', f'{S}/smallJ_t85_validated_keheatU_t00off_sb81_gmIC_del_flux_0_khu', 1800, '#1baf7a'),
        ('Hybrid, local keheat (B)', f'{S}/smallJ_t85_validated_keheat_t00off_sb81_gmIC_del_flux_0', 1800, '#eda100')]
iF = xr.open_mfdataset(sorted(glob.glob(ISCA + '/run*/atmos_3monthly.nc'))[-10:], combine='by_coords', decode_times=False)
p = iF.pfull.values * 100; k1 = int(np.argmin(np.abs(p - 1e5))); lat = iF.lat.values
prof = {'Isca drag_full': iF.ucomp.mean(['time', 'lon']).isel(pfull=k1).values}
for name, d, win, _ in RUNS:
    ds = xr.open_mfdataset(sorted(glob.glob(d + '/*_chunk_*.nc'))[-(win // 30):], combine='by_coords')
    prof[name] = ds.u.mean(['time', 'lon']).isel(level=k1).compute().values
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#52514e', 'axes.labelcolor': '#0b0b0b', 'xtick.color': '#52514e', 'ytick.color': '#52514e'})
fig, ax = plt.subplots(figsize=(6.3, 3.2))
ax.axhline(0, color='#c3c2b7', lw=0.8)
ax.plot(lat, prof['Isca drag_full'], color='#0b0b0b', lw=2, ls='--', label='Isca drag_full')
for name, _, _, c in RUNS: ax.plot(lat, prof[name], color=c, lw=2, label=name)
ax.set_xlim(0, 90); ax.set_xlabel('Latitude (°N)'); ax.set_ylabel('Time-mean zonal-mean u at ~1 bar (m/s)')
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.grid(axis='y', color='#e8e7e3', lw=0.6); ax.legend(frameon=False, fontsize=8, loc='upper right')
fig.tight_layout(); fig.savefig('heatflux_paper/fig_sb81_u1bar.png', dpi=200)
KE = [('Isca', 8.09), ('Sigma, none', 6.49), ('Sigma, keheat', 9.26), ('Hybrid, none', 10.45), ('Hybrid, uniform (A)', 10.47), ('Hybrid, keheat (B)', 12.29)]
fig, ax = plt.subplots(figsize=(6.3, 2.6))
y = np.arange(len(KE))[::-1]
ax.barh(y, [v for _, v in KE], color=['#52514e'] + ['#2a78d6'] * 5, height=0.6)
ax.axvspan(8.09 * 0.9, 8.09 * 1.1, color='#cde2fb', alpha=0.6, zorder=0)
for yy, (n, v) in zip(y, KE): ax.text(v + 0.15, yy, f'{v:.2f}', va='center', fontsize=8, color='#0b0b0b')
ax.set_yticks(y); ax.set_yticklabels([n for n, _ in KE]); ax.set_xlabel('KE of the time-mean flow (J/kg); shaded = Isca ±10 %')
for s in ('top', 'right'): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig('heatflux_paper/fig_sb81_ke.png', dpi=200)

doc = Document(); st = doc.styles['Normal']; st.font.name = 'Calibri'; st.font.size = Pt(10.5)
doc.add_heading('dinosaur hybrid (SB81) core: revalidation against Isca and the energy-return choice', 1)
doc.add_paragraph('worker-greyrad, 20 Nov 2026. For your decision on the paper configuration (default A, deadline 21 Nov 12:00 UTC). Branch greyrad-sb81 (local); details in heatflux_paper/sb81_revalidation.md.')
doc.add_heading('Summary', 2)
doc.add_paragraph(
 'The hybrid core fixes the problems it was adopted for. The polar top now matches Isca (85°N top three levels 131/126/119 K vs 132/126/119), '
 'and the 1-bar jets sit at Isca\'s latitudes (9/26–32/50–57° vs 11/30/51°). The temperatures stay within 0.6 K RMS. '
 'Its kinetic energy is too high, though. Measured like for like (KE of the time-mean flow, because Isca saves 90-day means), the hybrid core gives 10.5 J/kg against Isca\'s 8.1 (+29 %), '
 'and the equatorial 1-bar wind is −9 to −10 m/s against −4. A CPU audit found no wiring difference, so this comes from the core itself. '
 'The like-for-like metric also shows that the old sigma core was 20 % LOW (6.5): the earlier "KE match" came from comparing snapshots with means. '
 'Of the energy-return options, returning the filter\'s lost KE uniformly (Isca-style, A) gives the same KE as no return. '
 'Returning it locally (keheat, B) adds 1.8 J/kg. So I recommend A, with the core\'s KE excess documented as a known model difference.')
doc.add_heading('Options', 2)
t = doc.add_table(rows=1, cols=4); t.style = 'Light Grid Accent 1'
for c, h in zip(t.rows[0].cells, ['Option', 'Time-mean KE (Isca 8.09)', 'u_eq 1 bar (Isca −4.0)', 'Notes']): c.text = h
for row in [('A: hybrid + uniform return (recommended)', '10.47', '−9.0', 'Isca-like energy treatment; KE still rising 1.8 %/1,000 d'),
            ('B: hybrid + local keheat', '12.29', '−10.0', 'returns energy where it is lost; +1.8 J/kg vs A'),
            ('C: hybrid, no return', '10.45', '−10.0', 'leaks ~0.2 W/m² of energy'),
            ('(old) sigma core, no return', '6.49', '−5.4', 'unstable from Isca IC; polar top zigzag; jets misplaced')]:
    cells = t.add_row().cells
    for c, v in zip(cells, row): c.text = v
doc.add_heading('Figures', 2)
doc.add_picture('heatflux_paper/fig_sb81_ke.png', width=Cm(16))
doc.add_paragraph('Figure 1. KE of the time-mean flow over the last 1,800 days (fix-only sigma: last 1,000 d of a 2,000-d branch). Single runs. Shaded band: Isca ±10 %.')
doc.add_picture('heatflux_paper/fig_sb81_u1bar.png', width=Cm(16))
doc.add_paragraph('Figure 2. Time-mean zonal-mean zonal wind at the level nearest 1 bar, Northern Hemisphere, same windows.')
doc.add_heading('Caveats', 2)
for c in ['Every configuration is a single run. Branch runs reached equilibrium by different routes than Isca\'s from-scratch run (see LIKE_FOR_LIKE_sb81.md).',
          'A is still drifting slightly (+1.8 %/1,000 d). A ~3 GPU-h bracketing run (A started from the B end state) would confirm A ≈ C.',
          'Isca\'s exponential filter is not usable in dinosaur: it produced an eddy-KE runaway within 30 days.',
          'The physical explanations (why the hybrid core and local keheat add KE) are hypotheses that need your sign-off.']:
    doc.add_paragraph(c, style='List Bullet')
doc.add_heading('Decisions for you', 2)
for c in ['Paper configuration: A (default), B or C?',
          'Chase the hybrid-core KE excess before the sweep (start with a CPU comparison of the two cores\' energy conversion terms), or document it and proceed?']:
    doc.add_paragraph(c, style='List Number')
doc.save('heatflux_paper/sb81_config_review.docx'); print('ok')
