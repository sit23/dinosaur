#!/bin/bash
# 2,000-d fix+keheat branches from the +4 and +8 T85 sweep end states. Status -> $S/KHPOS.status; done-file $S/KHPOS.done.
cd "$(dirname "$0")/.."
export DINO_RUNS_DIR=/disca/share/sit204/dinosaur_runs
S=$DINO_RUNS_DIR; P=~/miniforge3/envs/dino/bin/python
for d in 4 8; do
  ck=$S/smallJ_t85_validated_del_flux_${d}_sweep/smallJ_t85_validated_del_flux_${d}_sweep_checkpoint.npz
  $P run_t85_smallJ_validated.py main 2000 5 --del_flux $d --from $ck --ckpt_days 50 --t00_offset --keheat --tag _br >> $S/KHPOS_df${d}.log 2>&1 \
    && echo "df$d ok $(date -u +%FT%TZ)" >> $S/KHPOS.status || echo "df$d FAILED $(date -u +%FT%TZ)" >> $S/KHPOS.status
done
cp $S/KHPOS.status $S/KHPOS.done
