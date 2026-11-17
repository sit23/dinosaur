"""Implied AHT with the zonal-mean column-energy storage subtracted (first/last snapshot of the window).
Usage: aht_storage_check.py RUN_DIR DEL_FLUX START END [STEP]"""
import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, aht_dinosaur as ad
run, d, a, b = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); st = int(sys.argv[5]) if len(sys.argv) > 5 else 2
fs = sorted(glob.glob(os.path.join(run, '*_chunk_*.nc')))[a:b:st]
pl = ad.Planet(kappa=0.3034, cp=3750 / 0.3034, del_flux=d)
acc = ad.accumulate(fs, pl); r = ad.transports(acc, pl)
lat = acc['lat']; w = ad.gauss_weights(lat); RAD = pl.radius
S = (acc['colE_last'] - acc['colE_first']).mean(0) / ((acc['day_last'] - acc['day_first']) * 86400)
Q = (acc['toa'] / acc['n']).mean(0) + pl.f_int(np.deg2rad(lat))
def implied(q):
  q = q - (q * w).sum() / w.sum(); ar = 2 * np.pi * RAD**2 * w
  return (np.cumsum(q * ar) - 0.5 * q * ar) / 1e15
i0, i1 = implied(Q), implied(Q - S)
tot = r['total']; n = lat > 0
print(f'{os.path.basename(run)} {a}:{b}: implied (stored) max {r["implied"].max():.2f}; recomputed {i0.max():.2f}; storage-corrected {i1.max():.2f}; direct {tot.max():.2f} PW')
print(f'   RMS(direct-implied) {np.sqrt(np.mean((tot - i0)**2)):.2f} -> storage-corrected {np.sqrt(np.mean((tot - i1)**2)):.2f} PW;  storage zonal range {S.min():+.2f}..{S.max():+.2f} W/m2')
