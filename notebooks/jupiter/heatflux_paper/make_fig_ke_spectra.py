"""fig_ke_spectra.png: (a) global eddy KE spectrum, (b) global KE flux (both vs physical wavelength, Young & Read 2017 marks),
(c) polar KE spectrum with Siegelman et al. 2022 slopes. Data: /disca/share/sit204/dinosaur_runs/spectra/*.npz."""
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = '/disca/share/sit204/dinosaur_runs/spectra/'
RUNS = [('0', '0', '#2a78d6'), ('4', '+4', '#eb6834'), ('8', '+8', '#1baf7a')]   # fixed categorical order (reference palette)
INK, INK2, GRID, REF = '#1f1f1e', '#5f5e5a', '#e4e3df', '#8a8984'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb'})
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
A = 25559.0; LJ = 2 * np.pi * 71492 / 25          # Y&R jet scale: n = 25 on Jupiter -> km
res = 2 * 627.0                                     # ~2 grid spacings at T85 on the small planet (km)
LF = 2 * np.pi * A / 64                            # n >= 64: filter-affected band (filter_sensitivity.md)
for key, lab, c in RUNS:
  d = np.load(D + f'{key}.npz'); n = d['n']; L = d['L_km']; i = (n >= 2) & (n <= 85)
  ax[0].loglog(L[i], d['Ee'][i], color=c, lw=2, label=f'del_flux {lab}')
  ax[1].semilogx(L[i], d['PiE'][i] * 1e6, color=c, lw=2, label=f'del_flux {lab}')
# (a) reference -5/3 slope and marks
Lr = np.array([2500, 9000.0]); ax[0].loglog(Lr, 0.06 * (Lr / 4000) ** (5 / 3), color=REF, lw=1.5, ls='--')
ax[0].text(5200, 0.016, 'Y&R 2017 slope: n$^{-5/3}$', color=INK2, fontsize=8, ha='left')
for a in ax[:2]:
  a.axvline(LJ, color=REF, lw=1, ls=':'); a.axvspan(1500, LF, color=GRID, lw=0)
  a.set_xlim(1.2e5, 1.7e3); a.grid(True, which='major', color=GRID, lw=0.6); a.set_xlabel('wavelength 2πa/n (km)')
ax[0].text(LJ * 1.05, 1.4e-3, 'Y&R jet scale\n(n=25 on Jupiter)', color=INK2, fontsize=8, ha='right')
ax[0].text(LF * 0.96, 1.4e-3, 'filter-\naffected', color=INK2, fontsize=8, ha='left')
ax[0].set_ylabel('eddy KE spectrum E$_n$ (m$^2$ s$^{-2}$)'); ax[0].set_ylim(1e-3, 1); ax[0].legend(frameon=False, loc='upper right')
ax[0].set_title('(a) Global eddy KE spectrum, 0.74 bar', loc='left', fontsize=10, color=INK)
# (b) Y&R flux magnitude band
ax[1].axhspan(-10, 10, color=GRID, alpha=0.6, lw=0); ax[1].axhline(0, color=INK2, lw=0.8)
ax[1].text(1.1e5, 8.3, 'Y&R 2017 flux magnitude ~10$^{-5}$ W kg$^{-1}$', color=INK2, fontsize=8)
ax[1].text(1.1e5, -16, 'inverse (upscale)', color=INK2, fontsize=8); ax[1].text(5.2e3, 6.2, 'forward', color=INK2, fontsize=8)
ax[1].set_ylabel('KE flux Π$_E$ (10$^{-6}$ W kg$^{-1}$; + = downscale)'); ax[1].set_ylim(-19, 12)
ax[1].set_title('(b) Global KE spectral flux, 0.74 bar', loc='left', fontsize=10, color=INK); ax[1].legend(frameon=False, loc='lower right')
# (c) polar spectra
for key, lab, c in RUNS:
  d = np.load(D + f'pol{key}.npz'); k = d['k']; i = k > 1 / 7000.0
  ax[2].loglog(1 / k[i], d['E'][i], color=c, lw=2, label=f'del_flux {lab}')
kb = 1 / 1600.0
JD = '/home/links/sit204/project_specific_codes/dowling_ingersoll_poles/.claude/worktrees/jpoles-analysis/data/derived/polar_spectra/'
for fn, lab, col, lw, Lmax in (('juno_n0103_siegelmangrid', 'Juno n01-n03 (Siegelman grid)', INK, 2.2, 650), ('juno_n0103_jpolesgrid', 'Juno regrids (45 km smoothing)', REF, 1.2, 2000), ('juno_n0204_jpolesgrid', None, REF, 1.2, 1100)):
  d = np.load(JD + fn + '.npz'); k = d['k']; i = k > 1 / Lmax   # wavelengths below ~half the box's shorter side
  ax[2].loglog(1 / k[i], d['E'][i], color=col, lw=lw, label=lab)
L3 = np.array([1600, 8000.0]); L43 = np.array([150, 1600.0]); E0 = 3e2
ax[2].loglog(L3, E0 * (L3 / 1600) ** 3, color=REF, lw=1.5, ls='--'); ax[2].loglog(L43, E0 * (L43 / 1600) ** (4 / 3), color=REF, lw=1.5, ls='--')
ax[2].axvline(1600, color=REF, lw=1, ls=':'); ax[2].axvspan(100, res, color=GRID, lw=0)
ax[2].text(7500, 60, 'dashed: Siegelman 2022\nslopes k$^{-3}$, k$^{-4/3}$', color=INK2, fontsize=8, ha='left'); ax[2].text(260, 6.0, 'k$^{-4/3}$', color=INK2, fontsize=8)
ax[2].text(1550, 1.2e5, 'break 1,600 km', color=INK2, fontsize=8, ha='right'); ax[2].text(1150, 1.2e5, 'unresolved at T85', color=INK2, fontsize=8, ha='left')
ax[2].set_xlim(8e3, 1e2); ax[2].set_ylim(1e-1, 3e5); ax[2].grid(True, which='major', color=GRID, lw=0.6)
ax[2].set_xlabel('wavelength 1/k (km)'); ax[2].set_ylabel('KE spectrum E(k) (m$^2$ s$^{-2}$ / cpkm)')
ax[2].set_title('(c) North-polar KE spectrum, ~1 bar', loc='left', fontsize=10, color=INK); ax[2].legend(frameon=False, loc='lower left', fontsize=8)
fig.savefig('fig_ke_spectra.png', dpi=150)
print('saved')
