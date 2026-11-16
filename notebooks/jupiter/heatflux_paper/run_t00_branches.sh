#!/bin/bash
# 2,000-d branches from the T85 sweep end states (0 and -8): float32-deadband fix alone, then fix + KE-to-heat.
# Runs sequentially on the GPU next to T170 (no preallocation). Status -> $S/T00BR.status; done-file $S/T00BR.done.
cd "$(dirname "$0")/.."
export DINO_RUNS_DIR=/disca/share/sit204/dinosaur_runs XLA_PYTHON_CLIENT_PREALLOCATE=false
S=$DINO_RUNS_DIR; P=~/miniforge3/envs/dino/bin/python
for flags in "--t00_offset" "--t00_offset --keheat"; do
  for d in 0 -8; do
    ck=$S/smallJ_t85_validated_del_flux_${d}_sweep/smallJ_t85_validated_del_flux_${d}_sweep_checkpoint.npz
    name="df${d}$(echo $flags | tr -d ' -')"
    $P run_t85_smallJ_validated.py main 2000 5 --del_flux $d --from $ck --ckpt_days 50 $flags --tag _br >> $S/T00BR_${name}.log 2>&1 \
      && echo "$name ok $(date -u +%FT%TZ)" >> $S/T00BR.status || echo "$name FAILED $(date -u +%FT%TZ)" >> $S/T00BR.status
  done
done
cp $S/T00BR.status $S/T00BR.done
