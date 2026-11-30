#!/bin/bash
# D68 production sweep (paper config = T5fix flags), FROM SCRATCH (D17): Isca global-mean T IC at rest, 540-d spin-up (dt 5),
# main to day 15,030 (dt 10), then a 2,010-d high-frequency segment (4-hourly, subset by hf_subset.py). Usage: run_sweep_d68.sh DEL_FLUX
# Pre-registration: sb81_revalidation.md "D68 production sweep". Status -> $S/SWEEP68_df$d.status, done-file $S/SWEEP68_df$d.done
cd "$(dirname "$0")/.."
export DINO_RUNS_DIR=/disca/share/sit204/dinosaur_runs XLA_PYTHON_CLIENT_PREALLOCATE=false
S=$DINO_RUNS_DIR; P=~/miniforge3/envs/dino/bin/python; T=2.19; d=$1; L=$S/SWEEP68_df$d
F="--core hybrid --ic gm --del_flux $d --t00_offset --keheat --keheat_uniform --div_order 4 --div_tau_h $T --vor_order 4 --vor_tau_h $T --temp_order 4 --temp_tau_h $T --vdiff --vdiff_mode both --vdiff_dissheat --vdiff_isca_heights"
NAME=smallJ_t85_validated_vdiffD_keheatU_t00off_sb81_gmIC_del_flux_${d}_D68
st() { echo "$1 $(date -u +%FT%TZ)" >> $L.status; }
$P run_t85_smallJ_validated.py spinup 540 5 $F --tag _D68 >> $L.log 2>&1 && st "spinup ok" \
 && $P run_t85_smallJ_validated.py main 15030 10 $F --tag _D68 >> $L.log 2>&1 && st "main ok" \
 && { mkdir -p $S/${NAME}hf; $P heatflux_paper/hf_subset.py $S/${NAME}hf $S/${NAME}hf/HF_DONE >> $L.hfsubset.log 2>&1 & } \
 && $P run_t85_smallJ_validated.py main 2010 10 $F --from $S/$NAME/${NAME}_checkpoint.npz --save_days 0.16666666666666666 --ckpt_days 5 --tag _D68hf >> $L.log 2>&1 && st "hf ok" \
 || st "FAILED"
touch $S/${NAME}hf/HF_DONE 2>/dev/null
cp $L.status $L.done
