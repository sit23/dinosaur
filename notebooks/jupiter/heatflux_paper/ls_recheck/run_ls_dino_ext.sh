#!/bin/bash
# Extend D1 and D3 to 2,500 d (resume from their 1,500-d checkpoints). Done-file $S/LSEXT.done.
cd "$(dirname "$0")/../.."
export DINO_RUNS_DIR=/disca/share/sit204/dinosaur_runs; S=$DINO_RUNS_DIR; P=~/miniforge3/envs/dino/bin/python
for v in D1 D3; do $P run_ls_recheck.py $v 2500 >> $S/LSRECHECK_$v.log 2>&1 && echo "$v ext ok $(date -u +%FT%TZ)" >> $S/LSEXT.status || echo "$v ext FAILED $(date -u +%FT%TZ)" >> $S/LSEXT.status; done
cp $S/LSEXT.status $S/LSEXT.done
