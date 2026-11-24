#!/bin/bash
# T4: hybrid + A with all-field del^8 high-wavenumber filter (tau 2.19 h at truncation); 6,000 d at dt 10 from the KHU end state.
cd "$(dirname "$0")/.."
export DINO_RUNS_DIR=/disca/share/sit204/dinosaur_runs
S=$DINO_RUNS_DIR; P=~/miniforge3/envs/dino/bin/python; T=2.19
ck=$S/smallJ_t85_validated_keheatU_t00off_sb81_gmIC_del_flux_0_khu/smallJ_t85_validated_keheatU_t00off_sb81_gmIC_del_flux_0_khu_checkpoint.npz
$P run_t85_smallJ_validated.py main 6000 10 --core hybrid --ic gm --del_flux 0 --from $ck --t00_offset --keheat --keheat_uniform \
   --div_order 4 --div_tau_h $T --vor_order 4 --vor_tau_h $T --temp_order 4 --temp_tau_h $T --tag _T4 >> $S/SB81T4.log 2>&1 \
  && echo "ok $(date -u +%FT%TZ)" >> $S/SB81T4.status || echo "FAILED $(date -u +%FT%TZ)" >> $S/SB81T4.status
cp $S/SB81T4.status $S/SB81T4.done
