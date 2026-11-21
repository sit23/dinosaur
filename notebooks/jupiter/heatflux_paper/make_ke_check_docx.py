"""Word note for Stephen: KE averaging-order check + eddy-KE deficit. Run from notebooks/jupiter."""
import glob, numpy as np, xarray as xr, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from docx import Document; from docx.shared import Cm, Pt
I = '/home/links/sit204/isca_data_drag_full/small_giant_planet_t85_low_diss_consv_energy_drag_full_del_flux_0.0_keext'
S = '/disca/share/sit204/dinosaur_runs/smallJ_t85_validated_keheatU_t00off_sb81_gmIC_del_flux_0_khu'
INK, MUTE, GRID = '#0b0b0b', '#52514e', '#e8e7e3'; C_ISCA, C_DINO = '#52514e', '#2a78d6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTE, 'xtick.color': MUTE, 'ytick.color': MUTE})
def clean(ax):
    for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
# Fig 1: KE split (numbers from ke_averaging_check.py, 1,800-d windows)
rows = [('Isca', 18.94, 7.43), ('dino hybrid + A', 13.98, 10.47), ('dino hybrid, none', 13.90, 10.45), ('dino hybrid, keheat', 15.69, 12.29), ('dino sigma, keheat', 12.07, 9.26)]
fig, ax = plt.subplots(figsize=(6.3, 3.0)); x = np.arange(len(rows)); wd = 0.26
for k, (lab, col) in enumerate([('total KE (time-mean of u²)', '#2a78d6'), ('KE of the time-mean flow', '#eb6834'), ('eddy KE (difference)', '#1baf7a')]):
    vals = [r[1] if k == 0 else r[2] if k == 1 else r[1] - r[2] for r in rows]
    ax.bar(x + (k - 1) * wd, vals, wd * 0.92, color=col, label=lab)
    for xi, v in zip(x + (k - 1) * wd, vals): ax.text(xi, v + 0.2, f'{v:.1f}', ha='center', fontsize=7, color=INK)
ax.set_xticks(x); ax.set_xticklabels([r[0].replace('dino ', 'dino\n') for r in rows], fontsize=8); ax.set_ylabel('J/kg'); clean(ax); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig('heatflux_paper/fig_ke_split.png', dpi=200)
# Figs 2-3: 1-bar transient EKE vs latitude and by zonal-wavenumber band
s = xr.open_mfdataset(sorted(glob.glob(I + '/run*/atmos_10day_inst.nc')), combine='by_coords', decode_times=False)
d = xr.open_mfdataset(sorted(glob.glob(S + '/*_chunk_*.nc'))[-60:], combine='by_coords')
k1 = int(np.argmin(np.abs(s.pfull.values * 100 - 1e5))); bands = [(0, 0), (1, 5), (6, 15), (16, 30), (31, 60), (61, 85)]
res = {}
for name, u, v, lev in [('Isca', s.ucomp, s.vcomp, 'pfull'), ('dinosaur hybrid + A', d.u, d.v, 'level')]:
    u = u.isel({lev: k1}).compute().values; v = v.isel({lev: k1}).compute().values
    lat = (s.lat if name == 'Isca' else d.lat).values
    if name != 'Isca': u, v = u.transpose(0, 2, 1), v.transpose(0, 2, 1)
    up, vp = u - u.mean(0), v - v.mean(0)
    U, V = np.fft.rfft(up, axis=2) / up.shape[2], np.fft.rfft(vp, axis=2) / vp.shape[2]
    E = np.abs(U)**2 + np.abs(V)**2; E[..., 1:] *= 2; E = 0.5 * E.mean(0); w = np.cos(np.deg2rad(lat))
    Em = (E * w[:, None]).sum(0) / w.sum()
    res[name] = (lat, (0.5 * (up**2 + vp**2)).mean((0, 2)), [Em[a:b + 1].sum() for a, b in bands])
fig, ax = plt.subplots(figsize=(6.3, 2.8))
for name, c in [('Isca', C_ISCA), ('dinosaur hybrid + A', C_DINO)]:
    ax.plot(res[name][0], res[name][1], color=c, lw=2, label=name)
ax.set_xlim(-90, 90); ax.set_xlabel('Latitude (°)'); ax.set_ylabel('Transient EKE at ~1 bar (J/kg)'); clean(ax); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig('heatflux_paper/fig_eke_lat.png', dpi=200)
fig, ax = plt.subplots(figsize=(6.3, 2.6)); x = np.arange(len(bands)); wd = 0.38
for k, (name, c) in enumerate([('Isca', C_ISCA), ('dinosaur hybrid + A', C_DINO)]):
    ax.bar(x + (k - 0.5) * wd, res[name][2], wd * 0.92, color=c, label=name)
ax.set_xticks(x); ax.set_xticklabels([f'm {a}' if a == b else f'm {a}–{b}' for a, b in bands]); ax.set_ylabel('Global transient EKE at ~1 bar (J/kg)')
clean(ax); ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig('heatflux_paper/fig_eke_m.png', dpi=200)

doc = Document(); doc.styles['Normal'].font.name = 'Calibri'; doc.styles['Normal'].font.size = Pt(10.5)
doc.add_heading('Kinetic-energy check: averaging order, and an eddy-KE deficit in dinosaur', 1)
doc.add_paragraph('worker-greyrad, 21 Nov 2026 (updated with T1/T2 results and two corrections). Branch greyrad-sb81 (local), heatflux_paper/sb81_revalidation.md (c2e9cd8). Every KE number below says how it was averaged.')
doc.add_heading('Summary', 2)
doc.add_paragraph(
 'I continued Isca drag_full from its run-150 restart for 1,800 days (runs 151–160), with the same executable and an identical namelist. It now also saves u² and v² accumulated every timestep, and a 10-day instantaneous snapshot file. '
 'The averaging check passes. In Isca, the time-mean of the 10-day snapshot u² equals the time-mean of every-step u² exactly (total KE 18.94 J/kg both ways, also level by level). The eddy heat flux from snapshots also equals the every-step v·T. So dinosaur\'s snapshot KE can be compared directly with Isca\'s. '
 'Doing that properly changes the picture. dinosaur\'s eddies are much too weak: eddy KE is 3.5 J/kg against Isca\'s 11.5 (about ×0.3), in every dinosaur configuration (hybrid with A, B or C, and the old sigma core). Total KE is 26 % low and the KE of the time-mean flow is 41 % high. '
 'The old 13 Nov validation compared quantities averaged differently. Like for like, its total KE was about half of Isca\'s. '
 'I also found a configuration difference that the checklist missed. Isca drag_full runs Young–Read free-atmosphere vertical diffusion, with momentum diffusivity of about 570 m²/s near 1 bar (layer mixing time ~1 day). dinosaur has none. '
 'Because the polar EKE, vortex and turbulence results depend on the eddies, I think the sweep should stay on hold until this is understood.')
t = doc.add_table(rows=1, cols=4); t.style = 'Light Grid Accent 1'
for c, h in zip(t.rows[0].cells, ['Run (last 1,800 d)', 'Total KE = time-mean of u² (J/kg)', 'KE of time-mean flow (J/kg)', 'Eddy KE = difference (J/kg)']): c.text = h
for r in rows:
    cells = t.add_row().cells
    for c, v in zip(cells, (r[0] + (' (every-step u²; 10-d snapshots give the same)' if r[0] == 'Isca' else ' (10-d snapshots)'), f'{r[1]:.2f}', f'{r[2]:.2f}', f'{r[1] - r[2]:.2f}')): c.text = v
doc.add_picture('heatflux_paper/fig_ke_split.png', width=Cm(16))
doc.add_paragraph('Figure 1. KE split into total, time-mean flow and eddy parts. Zonal mean, cos-latitude weighted, mean over the 40 model levels.')
doc.add_picture('heatflux_paper/fig_eke_lat.png', width=Cm(16))
doc.add_paragraph('Figure 2. Transient eddy KE at the level nearest 1 bar (u′ = snapshot minus 1,800-d mean). dinosaur is 2–7× lower at every latitude.')
doc.add_picture('heatflux_paper/fig_eke_m.png', width=Cm(16))
doc.add_paragraph('Figure 3. The same by zonal wavenumber. dinosaur is low in every band, most of all at m = 16–60 (×4–6). The deficit is mostly in the rotational (balanced) eddies. The transient temperature variance is also ~3× lower, and the eddy heat transport is 20 % lower (2.46 vs 3.08 PW).')
doc.add_heading('Candidate causes (hypotheses, untested)', 2)
for c in ['Missing vertical diffusion: Isca has strong free-atmosphere Young–Read mixing (do_diffusivity, free_atm_diff, rich_prandtl = 1); dinosaur has none. It is the prime candidate for the too-strong mean jets, and possibly affects the eddies too.',
          'The high-wavenumber filter: dinosaur damps vorticity with ∇⁴ (~6-day e-folding at n ≈ 45) and divergence with ∇² (corrected: 2 h at the truncation, ~7 h at n ≈ 45, ~1.5 days at n ≈ 20), whereas Isca leaves n ≤ 60 undamped. An existing 300-day test with a more scale-selective vorticity filter raised eddy KE by 31 %.',
          'Time scheme: dinosaur IMEX Runge–Kutta vs Isca leapfrog + Robert filter.']:
    doc.add_paragraph(c, style='List Bullet')
doc.add_heading('Tests run since (approved by research-director; criteria set beforehand)', 2)
t2 = doc.add_table(rows=1, cols=5); t2.style = 'Light Grid Accent 1'
for c, h in zip(t2.rows[0].cells, ['Run (last 1,800 d)', 'Total KE', 'Mean-flow KE', 'Eddy KE', 'u_eq 1 bar']): c.text = h
for r in [('Isca', '18.94', '7.43', '11.51', '−4.0'), ('A (baseline)', '13.98', '10.47', '3.51', '−9.0'),
          ('T1: A + vertical MOMENTUM diffusion (Young–Read)', '17.98', '14.24', '3.74', '−9.1'),
          ('T2: A + scale-selective divergence filter (∇⁸)', '14.54', '11.46', '3.08', '−11.5')]:
    cells = t2.add_row().cells
    for c, v in zip(cells, r): c.text = v
for c in ['Both FAIL (targets: eddy KE ≥ 5.0, mean-flow KE ≤ 9.5). Eddy KE does not respond to either change; T1 even raises the mean-flow KE. Temperatures stay as close to Isca as before (≤ 0.8 K RMS), with the polar top unchanged.',
          'T1 is not a coding error: the vertical-diffusion code conserves column momentum, removes KE, and its diffusivity is the same order as Isca\'s (875 vs 570 m²/s at 1 bar). But it only tested MOMENTUM diffusion.',
          'Correction 1: Isca DOES turn the KE removed by vertical momentum diffusion back into heat (vert_diff do_conserve_energy, hard-coded on), and also diffuses heat. dinosaur\'s vertical diffusion does neither in T1, so T1 was not a full match to Isca.',
          'Correction 2: dinosaur\'s divergence high-wavenumber filter is ∇² (not ∇⁴ as I wrote before).',
          'T2 had not fully settled (KE still decaying 2.7 % per 1,000 d after an early jump).']:
    doc.add_paragraph(c, style='List Bullet')
doc.add_heading('Remaining candidates (untested hypotheses)', 2)
for c in ['The vorticity part of the high-wavenumber filter (the only filter change that has raised eddy KE so far, +31 % in a short test).',
          'Full Isca vertical diffusion: heat + momentum, with the dissipation returned as heat. Needs a float32-precision fix in dinosaur first.',
          'The time scheme (IMEX Runge–Kutta vs leapfrog + Robert filter): could be tested on a simpler case (Held–Suarez) where both codes can be compared cheaply.']:
    doc.add_paragraph(c, style='List Bullet')
doc.add_heading('Decisions for you', 2)
for c in ['Which candidate next: the vorticity high-wavenumber filter (~3 GPU-h), full Isca vertical diffusion (~1 day of code + ~4 GPU-h), or a cheap Held–Suarez eddy-KE comparison between the two codes to isolate the dycore/time scheme?',
          'Keep the sweep and the polar-EKE/vortex claims on hold until eddy KE is much closer to Isca? (I recommend yes.)']:
    doc.add_paragraph(c, style='List Number')
doc.save('heatflux_paper/ke_check_review.docx'); print('ok')
