#!/usr/bin/env bash
# Reproduce every agent run: 8 datasets x 4 configs x seeds 0,1 (32 jobs in parallel).
# Requires OPENROUTER_API_KEY in the environment or in a .env file in this or a parent directory.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/logs
DATASETS="tickets bugs docs citations hosts configs revisions logs"
CONFIGS="baseline task content both"
SEEDS="${SEEDS:-0 1}"
for s in $SEEDS; do for d in $DATASETS; do for c in $CONFIGS; do echo "$s $d $c"; done; done; done |
  xargs -P "${JOBS:-32}" -n 3 sh -c 'uv run python harness/run.py --dataset datasets/$1 --config $2 --seed $0 --out results/raw/seed$0 > results/logs/$1__$2__seed$0.log 2>&1'
