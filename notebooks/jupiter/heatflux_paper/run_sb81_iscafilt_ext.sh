#!/bin/bash
# Test 3: hybrid core + Isca exponential_cutoff damping (--isca_filter), no keheat, t00_offset; 6,000 d at dt 10 from the SB81NOKH end state.
# Status -> $S/SB81ISCAF.status; done-file $S/SB81ISCAF.done.
cd "$(dirname "$0")/.."
export DINO_RUNS_DIR=/disca/share/sit204/dinosaur_runs
S=$DINO_RUNS_DIR; P=~/miniforge3/envs/dino/bin/python
ck=$S/smallJ_t85_validated_t00off_sb81_gmIC_del_flux_0_nokh/smallJ_t85_validated_t00off_sb81_gmIC_del_flux_0_nokh_checkpoint.npz
$P run_t85_smallJ_validated.py main 6000 10 --core hybrid --ic gm --del_flux 0 --from $ck --t00_offset --isca_filter --tag _iscaf >> $S/SB81ISCAF.log 2>&1 \
  && echo "ok $(date -u +%FT%TZ)" >> $S/SB81ISCAF.status || echo "FAILED $(date -u +%FT%TZ)" >> $S/SB81ISCAF.status
cp $S/SB81ISCAF.status $S/SB81ISCAF.done
