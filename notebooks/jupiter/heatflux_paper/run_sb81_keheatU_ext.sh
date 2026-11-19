#!/bin/bash
# Test 4 (option A): hybrid core + per-field filter + UNIFORM (Isca-style) return of the filter KE loss; 6,000 d at dt 10 from the SB81NOKH end state.
# Status -> $S/SB81KHU.status; done-file $S/SB81KHU.done.
cd "$(dirname "$0")/.."
export DINO_RUNS_DIR=/disca/share/sit204/dinosaur_runs
S=$DINO_RUNS_DIR; P=~/miniforge3/envs/dino/bin/python
ck=$S/smallJ_t85_validated_t00off_sb81_gmIC_del_flux_0_nokh/smallJ_t85_validated_t00off_sb81_gmIC_del_flux_0_nokh_checkpoint.npz
$P run_t85_smallJ_validated.py main 6000 10 --core hybrid --ic gm --del_flux 0 --from $ck --t00_offset --keheat --keheat_uniform --tag _khu >> $S/SB81KHU.log 2>&1 \
  && echo "ok $(date -u +%FT%TZ)" >> $S/SB81KHU.status || echo "FAILED $(date -u +%FT%TZ)" >> $S/SB81KHU.status
cp $S/SB81KHU.status $S/SB81KHU.done
