#!/bin/bash
# Edge-mode filter test (director-approved 2026-11-18): 300-d branches of -8 and 0 (fix+keheat end states),
# candidate 2: edge cutoff n > 75, tau 1 h, inside keheat (controls from run_edge_filter_test.sh). Output: /disca/share/sit204/dinosaur_runs/edgetest. Done-file EDGE2.done.
cd "$(dirname "$0")/.."
export DINO_RUNS_DIR=/disca/share/sit204/dinosaur_runs/edgetest
S=/disca/share/sit204/dinosaur_runs; P=~/miniforge3/envs/dino/bin/python
for d in -8 0; do
  ck=$S/smallJ_t85_validated_keheat_t00off_del_flux_${d}_br/smallJ_t85_validated_keheat_t00off_del_flux_${d}_br_checkpoint.npz
  for v in ec; do
    x=""; x="--edge_n0 75 --edge_tau_h 1"
    $P run_t85_smallJ_validated.py main 300 5 --del_flux $d --from $ck --ckpt_days 50 --t00_offset --keheat $x --tag _edge_$v >> $DINO_RUNS_DIR/df${d}_$v.log 2>&1 \
      && echo "df${d} $v ok $(date -u +%FT%TZ)" >> $DINO_RUNS_DIR/EDGE2.status || echo "df${d} $v FAILED $(date -u +%FT%TZ)" >> $DINO_RUNS_DIR/EDGE2.status
  done
done
cp $DINO_RUNS_DIR/EDGE2.status $DINO_RUNS_DIR/EDGE2.done
