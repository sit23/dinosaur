#!/bin/bash
# L&S recheck (D52): dinosaur D1, D3, D2 sequentially, 1,500 d each. Status/done in $S/LSRECHECK.{status,done}.
cd "$(dirname "$0")/../.."
export DINO_RUNS_DIR=/disca/share/sit204/dinosaur_runs
S=$DINO_RUNS_DIR; P=~/miniforge3/envs/dino/bin/python
for v in D1 D3 D2; do
  $P run_ls_recheck.py $v 1500 >> $S/LSRECHECK_$v.log 2>&1 && echo "$v ok $(date -u +%FT%TZ)" >> $S/LSRECHECK.status || echo "$v FAILED $(date -u +%FT%TZ)" >> $S/LSRECHECK.status
done
cp $S/LSRECHECK.status $S/LSRECHECK.done
