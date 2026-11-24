#!/bin/bash
# HS recheck: H1 then H3; each 200 d (from isothermal rest, t00 offset C=0) then resumed to 1,200 d (offset active from the spun-up state).
cd "$(dirname "$0")/../.."
export DINO_RUNS_DIR=/disca/share/sit204/dinosaur_runs; S=$DINO_RUNS_DIR; P=~/miniforge3/envs/dino/bin/python
for v in H1 H3; do
  $P run_hs_recheck.py $v 200 >> $S/HSRECHECK_$v.log 2>&1 && $P run_hs_recheck.py $v 1200 >> $S/HSRECHECK_$v.log 2>&1 \
    && echo "$v ok $(date -u +%FT%TZ)" >> $S/HSRECHECK.status || echo "$v FAILED $(date -u +%FT%TZ)" >> $S/HSRECHECK.status
done
cp $S/HSRECHECK.status $S/HSRECHECK.done
