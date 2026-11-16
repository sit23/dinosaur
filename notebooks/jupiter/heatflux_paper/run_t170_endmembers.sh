#!/bin/bash
# T170 end-member runs (del_flux -8 then +8): 2 x 2,500-d segments each (auto-resume, up to 3 tries per segment),
# then a 100-d 4-hourly high-frequency segment subset on the fly. Status lines -> $S/T170.status; done-file $S/T170.done.
cd "$(dirname "$0")/.."
export DINO_RUNS_DIR=/disca/share/sit204/dinosaur_runs
S=$DINO_RUNS_DIR; P=~/miniforge3/envs/dino/bin/python
seg () {  # name args...
  local name=$1; shift
  for try in 1 2 3; do
    $P run_t85_smallJ_validated.py "$@" >> $S/T170_${name}.log 2>&1 && { echo "$name ok (try $try) $(date -u +%FT%TZ)" >> $S/T170.status; return 0; }
    echo "$name FAILED try $try $(date -u +%FT%TZ)" >> $S/T170.status
    grep -q "Non-finite" $S/T170_${name}.log && return 1   # NaN: no point retrying
  done; return 1
}
for d in -8 8; do
  C=$S/T170_start_del_flux_${d}.npz
  seg "df${d}_seg1" main 2500 5 --trunc 170 --del_flux $d --from $C --ckpt_days 50 --tag _T170run || break
  seg "df${d}_seg2" main 5000 5 --trunc 170 --del_flux $d --from $C --ckpt_days 50 --tag _T170run || break
  R=$S/smallJ_t85_validated_T170_del_flux_${d}_T170run
  HF=$S/smallJ_t85_validated_T170_del_flux_${d}_T170hf
  mkdir -p $HF; rm -f $HF/HF_DONE
  $P heatflux_paper/hf_subset.py $HF $HF/HF_DONE >> $S/T170_df${d}_hfsubset.log 2>&1 &
  seg "df${d}_hf" main 100 5 --trunc 170 --del_flux $d --from $R/$(basename $R)_checkpoint.npz --save_days 0.16666666666666666 --ckpt_days 5 --tag _T170hf
  touch $HF/HF_DONE; wait
done
cp $S/T170.status $S/T170.done
