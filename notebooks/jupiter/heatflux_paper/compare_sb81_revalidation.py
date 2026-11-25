"""SB81 hybrid-core revalidation vs Isca drag_full, and the 13 Nov sigma-core run, days 25,200-27,000.
Reuses the functions in compare_dragfull.py. Run from notebooks/jupiter."""
import numpy as np
src = open('heatflux_paper/compare_dragfull.py').read().split('ir, iF = ')[0]
exec(src)
NEW = ('/disca/share/sit204/dinosaur_runs', 'smallJ_t85_validated_keheat_t00off_sb81_gmIC_del_flux_0')
OLD = ('/home/links/sit204/project_specific_codes/google_dinosaur/dinosaur/.claude/worktrees/greyrad-iscaIC/notebooks/jupiter/runs',
       'smallJ_t85_validated_gmIC_del_flux_0')
iF = isca(ISCA_FULL); p, bk = iF['p'], iF['bk']
mi = metrics(iF, p, bk, 12360.0)
below = p > 0.16e5            # below the sponge
lat = iF['lat']; i85 = int(np.argmin(np.abs(lat - 85))); i30 = int(np.argmin(np.abs(lat - 30))); k1 = int(np.argmin(np.abs(p - 1e5)))
print(f"{'run':14s} {'days':>13} {'KE':>6} {'u_eq':>6} {'u30':>6} {'Tpol':>6} {'vT PW@lat':>11} {'Tgm RMS':>7} {'Tzm RMS<sp':>10} {'max|dT|<sp':>10} {'top3 @85N':>18} nan")
def row(tag, d, m, ref=None):
    s = f"{tag:14s} {d['days'][0]:6.0f}-{d['days'][1]:6.0f} {m['ke']:6.2f} {m['eq_u']:6.1f} {float(d['u'][k1, i30]):6.1f} {m['tpol']:6.1f} {m['Hn']:5.2f}@{m['Hlat']:5.1f}"
    if ref is not None:
        dT = d['T'][below] - ref['T'][below]
        s += f" {np.sqrt(np.mean((m['Tgm'] - mi['Tgm'])**2)):7.2f} {np.sqrt(np.mean(dT**2)):10.2f} {np.abs(dT).max():10.2f}"
    else:
        s += ' ' * 30
    s += '   ' + '/'.join(f'{t:.0f}' for t in d['T'][:3, i85]) + f"  {d['nan']}"
    print(s)
for tag, (rd, name) in [('dino SB81', NEW), ('dino sigma', OLD)]:
    RUNS_DIR = rd
    d = dino(name, 1800); row(tag, d, metrics(d, p, bk, 3750.0 / 0.3034), iF)
row('Isca', iF, mi)
