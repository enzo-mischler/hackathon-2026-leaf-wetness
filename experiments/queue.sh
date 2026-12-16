#!/bin/bash
# Runs the bench on the school server, one training at a time (bash experiments/queue.sh [PID of a running cache step])
cd "$(dirname "$0")/.."; PY="../venv/bin/python -W ignore"; export TRAIN=../data/train BENCH=bench N_JOBS=16
mkdir -p bench
[ -n "$1" ] && while kill -0 $1 2>/dev/null; do sleep 10; done
$PY experiments/bench.py cache >> bench/cache.log 2>&1 || { touch bench/cache.failed; exit 1; }
touch bench/cache.done
for n in v4 B8_sim B8_sim_q B9_sim_c B8_sim2 B1_hourly B1_neural B1_both B2 B6_sea B7_sens B7_sens_sea B4_mcs200 B4_mcs400 B4_extra B4_path1 B4_path10 \
         B5_huber B5_mono C2 B1_daily B6_sea_only C1_lgb2 C1_neural3 C1 C3_0.02 C3_0.05 B9_sim_cw B9_sim_cq B8_sim_qg; do
  [ -e bench/oof_$n.parquet ] && { touch bench/$n.done; continue; }
  $PY experiments/bench.py run $n > bench/$n.log 2>&1 && touch bench/$n.done || touch bench/$n.failed
done
touch bench/all.done
