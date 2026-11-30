#!/bin/bash
# D68 sweep, del_flux 0: 2,010-d high-frequency (4-hourly) segment from the T5fixext end state (10,020 d; branched lineage, approved 30 Nov).
cd "$(dirname "$0")/.."
export DINO_RUNS_DIR=/disca/share/sit204/dinosaur_runs XLA_PYTHON_CLIENT_PREALLOCATE=false
S=$DINO_RUNS_DIR; P=~/miniforge3/envs/dino/bin/python; T=2.19; L=$S/SWEEP68_df0hf
R=smallJ_t85_validated_vdiffD_keheatU_t00off_sb81_gmIC_del_flux_0_T5fixext; H=$S/smallJ_t85_validated_vdiffD_keheatU_t00off_sb81_gmIC_del_flux_0_T5fixhf
mkdir -p $H; $P heatflux_paper/hf_subset.py $H $H/HF_DONE >> $L.hfsubset.log 2>&1 &
$P run_t85_smallJ_validated.py main 2010 10 --core hybrid --ic gm --del_flux 0 --from $S/$R/${R}_checkpoint.npz --t00_offset --keheat --keheat_uniform \
   --div_order 4 --div_tau_h $T --vor_order 4 --vor_tau_h $T --temp_order 4 --temp_tau_h $T \
   --vdiff --vdiff_mode both --vdiff_dissheat --vdiff_isca_heights --save_days 0.16666666666666666 --ckpt_days 5 --tag _T5fixhf >> $L.log 2>&1 \
  && echo "ok $(date -u +%FT%TZ)" >> $L.status || echo "FAILED $(date -u +%FT%TZ)" >> $L.status
touch $H/HF_DONE; cp $L.status $L.done
