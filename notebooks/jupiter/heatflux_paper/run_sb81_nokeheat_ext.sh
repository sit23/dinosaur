#!/bin/bash
# Attribution test 2: hybrid core WITHOUT keheat (t00_offset kept), branched from the SB81 revalidation end state, 6,000 d at dt 10.
# Compare with sigma fix-only (~9.0 J/kg): isolates the core. Status -> $S/SB81NOKH.status; done-file $S/SB81NOKH.done.
cd "$(dirname "$0")/.."
export DINO_RUNS_DIR=/disca/share/sit204/dinosaur_runs
S=$DINO_RUNS_DIR; P=~/miniforge3/envs/dino/bin/python
ck=$S/smallJ_t85_validated_keheat_t00off_sb81_gmIC_del_flux_0/smallJ_t85_validated_keheat_t00off_sb81_gmIC_del_flux_0_checkpoint.npz
$P run_t85_smallJ_validated.py main 6000 10 --core hybrid --ic gm --del_flux 0 --from $ck --t00_offset --tag _nokh >> $S/SB81NOKH.log 2>&1 \
  && echo "ok $(date -u +%FT%TZ)" >> $S/SB81NOKH.status || echo "FAILED $(date -u +%FT%TZ)" >> $S/SB81NOKH.status
cp $S/SB81NOKH.status $S/SB81NOKH.done
