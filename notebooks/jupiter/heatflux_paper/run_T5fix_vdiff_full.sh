#!/bin/bash
# T5-fix (27 Nov, increment-form vdiff, 6aac125): T4 (hybrid + A + all-field del^8) + full Young-Read vertical diffusion (heat + momentum + dissipative heating, Isca heights); 6,000 d from the T4 end state.
cd "$(dirname "$0")/.."
export DINO_RUNS_DIR=/disca/share/sit204/dinosaur_runs
S=$DINO_RUNS_DIR; P=~/miniforge3/envs/dino/bin/python; T=2.19
ck=$S/smallJ_t85_validated_keheatU_t00off_sb81_gmIC_del_flux_0_T4/smallJ_t85_validated_keheatU_t00off_sb81_gmIC_del_flux_0_T4_checkpoint.npz
$P run_t85_smallJ_validated.py main 6000 10 --core hybrid --ic gm --del_flux 0 --from $ck --t00_offset --keheat --keheat_uniform \
   --div_order 4 --div_tau_h $T --vor_order 4 --vor_tau_h $T --temp_order 4 --temp_tau_h $T \
   --vdiff --vdiff_mode both --vdiff_dissheat --vdiff_isca_heights --tag _T5fix >> $S/SB81T5fix.log 2>&1 \
  && echo "ok $(date -u +%FT%TZ)" >> $S/SB81T5fix.status || echo "FAILED $(date -u +%FT%TZ)" >> $S/SB81T5fix.status
cp $S/SB81T5fix.status $S/SB81T5fix.done
