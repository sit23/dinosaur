#!/bin/bash
# T5fix extension: +4,020 d (134 x 30-d chunks) from the T5fix end state (approved 27 Nov; criteria pre-registered in sb81_revalidation.md).
cd "$(dirname "$0")/.."
export DINO_RUNS_DIR=/disca/share/sit204/dinosaur_runs
S=$DINO_RUNS_DIR; P=~/miniforge3/envs/dino/bin/python; T=2.19
ck=$S/smallJ_t85_validated_vdiffD_keheatU_t00off_sb81_gmIC_del_flux_0_T5fix/smallJ_t85_validated_vdiffD_keheatU_t00off_sb81_gmIC_del_flux_0_T5fix_checkpoint.npz
$P run_t85_smallJ_validated.py main 4020 10 --core hybrid --ic gm --del_flux 0 --from $ck --t00_offset --keheat --keheat_uniform \
   --div_order 4 --div_tau_h $T --vor_order 4 --vor_tau_h $T --temp_order 4 --temp_tau_h $T \
   --vdiff --vdiff_mode both --vdiff_dissheat --vdiff_isca_heights --tag _T5fixext >> $S/SB81T5fixext.log 2>&1 \
  && echo "ok $(date -u +%FT%TZ)" >> $S/SB81T5fixext.status || echo "FAILED $(date -u +%FT%TZ)" >> $S/SB81T5fixext.status
cp $S/SB81T5fixext.status $S/SB81T5fixext.done
