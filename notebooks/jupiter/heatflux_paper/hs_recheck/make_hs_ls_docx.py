"""Word note for Stephen: Held-Suarez + Lian & Showman checks (D52). Run from notebooks/jupiter."""
import glob, numpy as np, xarray as xr, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from docx import Document; from docx.shared import Cm, Pt
I = '/home/links/sit204/isca_data_ls_recheck/held_suarez_t42_ke_recheck'; S = '/disca/share/sit204/dinosaur_runs'
MUTE, GRID, INK = '#52514e', '#e8e7e3', '#0b0b0b'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTE, 'xtick.color': MUTE, 'ytick.color': MUTE})
def clean(ax):
    for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
# Fig 1: HS KE split (analyse_hs.py, mass-weighted, days 200-1,200)
rows = [('Isca', 129.80, 60.25), ('dinosaur, ∇⁸\nhigh-wavenumber filter', 131.41, 59.58), ('dinosaur, paper\nhigh-wavenumber filter', 117.47, 63.84)]
fig, ax = plt.subplots(figsize=(6.3, 2.9)); x = np.arange(3); wd = 0.26
for k, (lab, col) in enumerate([('total KE (time-mean of u²)', '#2a78d6'), ('KE of the time-mean flow', '#eb6834'), ('eddy KE (difference)', '#1baf7a')]):
    vals = [r[1] if k == 0 else r[2] if k == 1 else r[1] - r[2] for r in rows]
    ax.bar(x + (k - 1) * wd, vals, wd * 0.92, color=col, label=lab)
    for xi, v in zip(x + (k - 1) * wd, vals): ax.text(xi, v + 1.5, f'{v:.0f}', ha='center', fontsize=7, color=INK)
ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=8); ax.set_ylabel('J/kg (mass-weighted)'); clean(ax); ax.legend(frameon=False, fontsize=8, loc='upper center', ncol=3)
ax.set_ylim(0, 185); fig.tight_layout(); fig.savefig('heatflux_paper/hs_recheck/fig_hs_ke.png', dpi=200)
# Fig 2: HS zonal-mean u at the jet level (time mean days 200-1,200)
s = xr.open_mfdataset(sorted(glob.glob(I + '/run*/atmos_5day_inst.nc')), combine='by_coords', decode_times=False)
t = s.time.values - s.time.values.min() + 5; ui = s.ucomp.sel(time=s.time[t > 200]).mean(['time', 'lon']).values
k = int(np.unravel_index(np.argmax(ui), ui.shape)[0]); lat = s.lat.values
fig, ax = plt.subplots(figsize=(6.3, 2.7))
ax.plot(lat, ui[k], color=MUTE, lw=2, ls='--', label='Isca')
for v, c, lab in [('H3', '#1baf7a', 'dinosaur, ∇⁸ high-wavenumber filter'), ('H1', '#2a78d6', 'dinosaur, paper high-wavenumber filter')]:
    d = xr.open_mfdataset(sorted(glob.glob(f'{S}/hs_recheck_t42_{v}/*_chunk_*.nc')), combine='by_coords'); d = d.sel(time=d.time[d.time.values.astype(float) > 200])
    ax.plot(d.lat.values, d.u.mean(['time', 'lon']).isel(level=k).values, color=c, lw=2, label=lab)
ax.axhline(0, color='#c3c2b7', lw=0.8); ax.set_xlim(-90, 90); ax.set_xlabel('Latitude (°)'); ax.set_ylabel(f'[ū] at level {k+1} (~{s.pfull.values[k]:.0f} hPa), m/s')
clean(ax); ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig('heatflux_paper/hs_recheck/fig_hs_u.png', dpi=200)

doc = Document(); doc.styles['Normal'].font.name = 'Calibri'; doc.styles['Normal'].font.size = Pt(10.5)
doc.add_heading('dinosaur vs Isca on simple test cases: with a matched high-wavenumber filter dinosaur reproduces Isca\'s Held–Suarez KE', 1)
doc.add_paragraph('worker-greyrad, 24 Nov 2026 (D52); revised 25 Nov after paper-reviewer round 1. Branch greyrad-sb81: heatflux_paper/hs_recheck/RESULT_HS.md and ls_recheck/RESULT_LS.md. All runs pre-registered. KE averaging order: total KE = time-mean of u² (Isca accumulates u² every step; checked equal to its own 5-day snapshots, ratio 1.000); mean-flow KE = KE of the time-mean flow; eddy KE = difference.')
doc.add_heading('Summary', 2)
doc.add_paragraph(
 'In the standard Held–Suarez test (Earth, T42, identical 25 levels in both codes), dinosaur with a scale-selective ∇⁸ high-wavenumber filter matched to Isca\'s reproduces Isca\'s kinetic energy almost exactly: eddy KE 1.03× and mean-flow KE 1.01× Isca, in both halves of a 1,000-day window. '
 'With the paper\'s per-field high-wavenumber filter (divergence ∇² at 2 h, vorticity ∇⁴ at 12 h, temperature ∇⁴ at 24 h) dinosaur loses about 22 % of the eddy KE, and the jets sit about 4° further poleward in both hemispheres. '
 'So with a matched high-wavenumber filter dinosaur reproduces Isca\'s Held–Suarez KE partition, and the paper high-wavenumber filter is the main suspect for the weak eddies in the grey-radiation runs. Held–Suarez does not test the grey-radiation setup directly, because Isca\'s grey run uses a different filter (an exponential cutoff). In grey radiation the ∇⁸ filter raised dinosaur\'s eddy KE from 0.31× to 0.70× Isca but made the mean flow about 2× too strong. I am now running Isca\'s grey setup with the same ∇⁸ filter, so both codes use the same filter.')
doc.add_picture('heatflux_paper/hs_recheck/fig_hs_ke.png', width=Cm(16))
doc.add_paragraph('Figure 1. Held–Suarez KE split, days 200–1,200, mass-weighted, cos-latitude weighted.')
doc.add_picture('heatflux_paper/hs_recheck/fig_hs_u.png', width=Cm(16))
doc.add_paragraph('Figure 2. Time-mean zonal-mean wind at the jet level. Fitted jet latitudes: Isca −41.4°/+40.7°; paper filter −44.9°/+44.9° (about 4° poleward in both hemispheres); ∇⁸ filter −37.0°/+41.0° (single-run scatter of similar size).')
doc.add_heading('Correction: Lian & Showman (summer setup) cannot test the eddies', 2)
for c in ['The summer L&S comparison checked the mean flow properly but not the eddies: Isca saved only 10-day means, dinosaur only snapshots 10–50 days apart. The mean-flow results stand; the eddy comparisons were not like for like.',
          'I re-ran L&S mode B at T85 in both codes with consistent diagnostics. After 1,500 days the paper high-wavenumber filter seemed to give 0.36× Isca\'s eddy KE and the ∇⁸ filter 0.94×. But extending to 2,500 days changed these to 0.76× and 0.66×. In this setup the eddies are only about 1 % of the KE, too small and noisy to tell the high-wavenumber filters apart. I have withdrawn that eddy result.',
          'What L&S does show: the paper high-wavenumber filter gives a weaker deep, mass-weighted mean flow than Isca, and the gap is widening (0.70× then 0.60×; both runs still drifting), while the ∇⁸ filter matches it (1.00× in both windows).']:
    doc.add_paragraph(c, style='List Bullet')
doc.add_heading('Decisions for you', 2)
for c in ['After the Isca grey ∇⁸ run: switch the paper configuration to the ∇⁸ high-wavenumber filter?',
          'The sweep stays on hold until you choose the high-wavenumber filter.']:
    doc.add_paragraph(c, style='List Number')
doc.save('heatflux_paper/hs_recheck/hs_ls_review.docx'); print('ok')
