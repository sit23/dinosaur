#!/bin/bash
# Attribution test for the SB81 revalidation KE excess (+67 %): is it keheat or the hybrid core?
# Sigma core + t00_offset + keheat, del_flux 0, continued from the 2,000-d _br branch for 6,000 d more at dt 10 min.
# Status -> $S/KHEXT.status; done-file $S/KHEXT.done.
cd "$(dirname "$0")/.."
export DINO_RUNS_DIR=/disca/share/sit204/dinosaur_runs
S=$DINO_RUNS_DIR; P=~/miniforge3/envs/dino/bin/python
ck=$S/smallJ_t85_validated_keheat_t00off_del_flux_0_br/smallJ_t85_validated_keheat_t00off_del_flux_0_br_checkpoint.npz
$P run_t85_smallJ_validated.py main 6000 10 --del_flux 0 --from $ck --t00_offset --keheat --tag _ext >> $S/KHEXT.log 2>&1 \
  && echo "ok $(date -u +%FT%TZ)" >> $S/KHEXT.status || echo "FAILED $(date -u +%FT%TZ)" >> $S/KHEXT.status
cp $S/KHEXT.status $S/KHEXT.done
