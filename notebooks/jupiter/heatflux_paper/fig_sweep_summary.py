"""Summary figure for the del_flux sweep: 1-bar zonal-mean u, 1-bar EKE, and total northward AHT vs latitude."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d = np.load(sys.argv[1])
runs = ['-8', '-4', '0', '4', '8']
col = {'-8': '#1d5fb0', '-4': '#6aa3e8', '0': '#7a7974', '4': '#ec8a89', '8': '#b52f2e'}  # diverging blue-gray-red
lab = {'-8': '−8 (pole-enhanced)', '-4': '−4', '0': '0 (uniform)', '4': '+4', '8': '+8 (equator-enhanced)'}
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#52514e', 'axes.labelcolor': '#0b0b0b',
                     'xtick.color': '#52514e', 'ytick.color': '#52514e', 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(3, 1, figsize=(7, 9), sharex=True, facecolor='#fcfcfb')
for a in ax:
  a.set_facecolor('#fcfcfb'); a.grid(color='#e6e5e1', lw=0.6); a.axhline(0, color='#a3a29d', lw=0.8)
for r in runs:
  lat = d[f'{r}_lat']
  ax[0].plot(lat, d[f'{r}_u1'], color=col[r], lw=2, label=lab[r])
  ax[1].plot(lat, d[f'{r}_ek1'], color=col[r], lw=2)
  ax[2].plot(lat, d[f'{r}_total'], color=col[r], lw=2)
ax[0].set_ylabel('zonal-mean u at 1 bar (m/s)')
ax[1].set_ylabel('eddy kinetic energy at 1 bar (J/kg)')
ax[2].set_ylabel('northward heat transport (PW)')
ax[2].set_xlabel('latitude (°)'); ax[2].set_xlim(-90, 90); ax[2].set_xticks(range(-90, 91, 30))
fig.legend(*ax[0].get_legend_handles_labels(), title='del_flux (W/m²)', frameon=False, fontsize=9, title_fontsize=9, loc='upper center', ncol=5, bbox_to_anchor=(0.5, 0.965))
ax[1].annotate('pole-most row only (88.9°)', xy=(88.9, 38), xytext=(36, 32), fontsize=8, color='#52514e', arrowprops=dict(arrowstyle='-', color='#a3a29d', lw=0.8))
ax[1].annotate('pole-most row only (−88.9°)', xy=(-88.9, 38), xytext=(-75, 32), fontsize=8, color='#52514e', arrowprops=dict(arrowstyle='-', color='#a3a29d', lw=0.8))
fig.suptitle('Internal-heat-flux sweep, small Jupiter T85 (last 3,000 d)', x=0.02, ha='left', fontsize=11, color='#0b0b0b')
fig.tight_layout(rect=(0, 0, 1, 0.93))
out = sys.argv[2]; fig.savefig(out, dpi=150, facecolor='#fcfcfb'); print('wrote', out)
