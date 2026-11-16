#!/bin/bash
# Start run_t00_branches.sh once no T170 python has run for 2 consecutive checks (2 min apart).
# The pattern uses [_] so it never matches this script's own command line.
cd "$(dirname "$0")"
idle=0
while [ $idle -lt 2 ]; do
  if pgrep -f "python run_t85_smallJ_validated.py.*[_]T170" > /dev/null; then idle=0; else idle=$((idle+1)); fi
  sleep 120
done
echo "branches started $(date -u +%FT%TZ)" >> /disca/share/sit204/dinosaur_runs/T00BR.status
./run_t00_branches.sh
