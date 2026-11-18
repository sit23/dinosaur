#!/bin/bash
# SB81 hybrid-core revalidation vs Isca drag_full (Stephen approved 2026-11-18).
# From scratch: gm IC at rest, Isca staging (540 d spin-up at dt 5 min, then dt 10 min to day 27,000).
# Status -> $S/SB81VAL.status; done-file $S/SB81VAL.done.
cd "$(dirname "$0")/.."
export DINO_RUNS_DIR=/disca/share/sit204/dinosaur_runs
S=$DINO_RUNS_DIR; P=~/miniforge3/envs/dino/bin/python
F="--core hybrid --ic gm --t00_offset --keheat"
$P run_t85_smallJ_validated.py spinup 540 5 $F >> $S/SB81VAL_spinup.log 2>&1 \
  && echo "spinup ok $(date -u +%FT%TZ)" >> $S/SB81VAL.status \
  && $P run_t85_smallJ_validated.py main 27000 $F >> $S/SB81VAL_main.log 2>&1 \
  && echo "main ok $(date -u +%FT%TZ)" >> $S/SB81VAL.status \
  || echo "FAILED $(date -u +%FT%TZ)" >> $S/SB81VAL.status
cp $S/SB81VAL.status $S/SB81VAL.done
