#!/bin/bash
# Pull every result artifact back from Great Lakes.
# Safe to run repeatedly; rsync only transfers what changed.
#
#   bash hpc/fetch_results.sh
#
# If SSH has expired (ControlPersist is 8h and a laptop sleep drops it),
# re-authenticate once first:   ssh greatlakes.arc-ts.umich.edu true
set -uo pipefail
HOST="${HOST:-greatlakes.arc-ts.umich.edu}"
BASE="${BASE:-ProjectA_baselines}"
LOCAL_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" true 2>/dev/null; then
  echo "No authenticated SSH session. Run:  ssh $HOST true   (password + Duo)"
  exit 1
fi

echo "== job states =="
ssh -o BatchMode=yes "$HOST" \
  'sacct -S $(date -d "2 days ago" +%F 2>/dev/null || date -v-2d +%F) \
   --format=JobID%16,JobName%16,State%12,Elapsed -n 2>/dev/null \
   | grep -Ev "\.batch|\.extern" | grep projA' || true

echo
echo "== fetching artifacts =="
for d in results/baselines results/ablation results/timing; do
  mkdir -p "$LOCAL_ROOT/$d"
  rsync -a "$HOST:$BASE/$d/" "$LOCAL_ROOT/$d/" 2>/dev/null \
    && echo "  ok  $d" || echo "  --  $d (nothing yet)"
done

mkdir -p "$LOCAL_ROOT/hpc/logs"
rsync -a --include='*.log' --exclude='*' "$HOST:$BASE/hpc/" "$LOCAL_ROOT/hpc/logs/" 2>/dev/null \
  && echo "  ok  hpc/logs" || true

echo
echo "== local artifact counts =="
for d in results/baselines results/ablation results/timing; do
  n=$(ls "$LOCAL_ROOT/$d"/*.json "$LOCAL_ROOT/$d"/*.jsonl 2>/dev/null | wc -l | tr -d ' ')
  echo "  $d: $n files"
done

echo
echo "Next: python3 code/make_paper_tables.py   # regenerates tables + prose/cost macros"
echo "      cd manuscript/overleaf/Project_A_JS && tectonic -X compile main.tex --outdir ../../build"

