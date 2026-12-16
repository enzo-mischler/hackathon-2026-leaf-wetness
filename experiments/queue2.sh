#!/bin/bash
# Second queue: waits for the end of the first one (bash experiments/queue2.sh)
cd "$(dirname "$0")/.."; PY="../venv/bin/python -W ignore"; export TRAIN=../data/train BENCH=bench N_JOBS=16
until [ -f bench/all.done ] || [ -f bench/cache.failed ]; do sleep 20; done
for n in B6_sea B6_sea_only; do
  $PY experiments/bench.py run $n > bench/$n.log 2>&1 && touch bench/$n.done || touch bench/$n.failed
done
touch bench/all2.done
