#!/bin/bash
# Reruns the baseline comparison and the mechanism ablation on one machine.
# No cluster required.
#   1) the 7 baselines on all 5 stratified splits
#   2) aggregate them
#   3) the target-excluded vs target-included ablation, split by split
#
# The accelerator is auto-detected (CUDA, then Apple MPS, then CPU). Override
# with e.g.  DEV=cpu ./reproduce.sh
set -uo pipefail
cd "$(dirname "$0")/code"
DEV="${DEV:-}"
if [ -z "$DEV" ]; then
  DEV=$(python3 -c "from config import default_device; print(default_device())")
fi
echo "device: $DEV"

for i in 0 1 2 3 4; do
  echo "=== BASELINES split $i ($(date +%H:%M:%S)) ==="
  python3 run_baselines.py --split-mode stratified --split-idx "$i" --device "$DEV" \
    || echo "BASELINE SPLIT $i FAILED"
done
python3 run_baselines.py --split-mode stratified --aggregate || echo "AGGREGATE FAILED"

for i in 0 1 2 3 4; do
  echo "=== ABLATION split $i ($(date +%H:%M:%S)) ==="
  python3 run_ablation_target_included.py --split-idx "$i" --arms both --device "$DEV" \
    || echo "ABLATION SPLIT $i FAILED"
  python3 run_ablation_target_included.py --aggregate || true
done
echo "=== ALL LOCAL RERUNS DONE ($(date +%H:%M:%S)) ==="
