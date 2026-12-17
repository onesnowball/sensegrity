#!/bin/bash
# Upload the baseline package to Great Lakes and submit the Slurm jobs.
# Run LOCALLY from the Project_A_Finale directory:
#     bash hpc/upload_and_submit.sh
#
# Requires an authenticated SSH ControlMaster socket (config already has
# ControlPersist 8h). If none is live, authenticate once first:
#     ssh greatlakes.arc-ts.umich.edu true
# then re-run this script.
#
# Overridable: HOST, BASE (remote dir), ACCOUNT, PARTITION, SKIP_DATA=1
set -euo pipefail

HOST="${HOST:-greatlakes.arc-ts.umich.edu}"
BASE="${BASE:-ProjectA_baselines}"           # relative to remote $HOME
PARTITION="${PARTITION:-gpu}"
LOCAL_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "== 1. Connection check =="
if ! ssh -o BatchMode=yes -o ConnectTimeout=8 "$HOST" true 2>/dev/null; then
  echo "No authenticated session. Run once:  ssh $HOST true   (password + Duo)"
  echo "The ControlMaster socket persists 8h; then re-run this script."
  exit 1
fi
echo "   OK ($(ssh -o BatchMode=yes "$HOST" 'whoami')@$HOST)"

echo "== 2. Slurm account =="
if [ -z "${ACCOUNT:-}" ]; then
  ACCOUNTS=$(ssh -o BatchMode=yes "$HOST" \
    "sacctmgr -nP show assoc user=\$USER format=account" | sort -u | grep -v '^$')
  N=$(echo "$ACCOUNTS" | wc -l | tr -d ' ')
  if [ "$N" -eq 1 ]; then
    ACCOUNT="$ACCOUNTS"
  else
    ACCOUNT=$(echo "$ACCOUNTS" | grep -i shao | head -1 || true)
    [ -z "$ACCOUNT" ] && ACCOUNT=$(echo "$ACCOUNTS" | head -1)
    echo "   Multiple accounts found:"; echo "$ACCOUNTS" | sed 's/^/     /'
  fi
fi
echo "   Using account: $ACCOUNT  partition: $PARTITION"

echo "== 3. Upload code + splits + screening =="
ssh -o BatchMode=yes "$HOST" "mkdir -p $BASE/code $BASE/hpc $BASE/data \
  $BASE/results/single_sensor/splits $BASE/results/single_sensor/screening \
  $BASE/results/baselines"
rsync -av --include='*.py' --exclude='*' \
  "$LOCAL_ROOT/code/" "$HOST:$BASE/code/"
rsync -av "$LOCAL_ROOT/hpc/" "$HOST:$BASE/hpc/"
rsync -av "$LOCAL_ROOT/results/single_sensor/splits/" \
  "$HOST:$BASE/results/single_sensor/splits/"
rsync -av "$LOCAL_ROOT/results/single_sensor/screening/" \
  "$HOST:$BASE/results/single_sensor/screening/"

if [ "${SKIP_DATA:-0}" != "1" ]; then
  echo "== 4. Upload data cache (~825 MB — skipped automatically if unchanged) =="
  rsync -av --progress "$LOCAL_ROOT/data/runs_cache_1030_2025.pkl" "$HOST:$BASE/data/"
else
  echo "== 4. Data upload skipped (SKIP_DATA=1) =="
fi

echo "== 5. Python environment =="
ssh -o BatchMode=yes "$HOST" "bash $BASE/hpc/setup_env.sh"

echo "== 6. Submit =="
ARRAY_ID=$(ssh -o BatchMode=yes "$HOST" \
  "cd $BASE/hpc && BASE=\$HOME/$BASE sbatch --parsable \
     --account=$ACCOUNT --partition=$PARTITION \
     --export=ALL,BASE=\$HOME/$BASE baselines.sbat")
echo "   Array job: $ARRAY_ID (splits 0-4)"
AGG_ID=$(ssh -o BatchMode=yes "$HOST" \
  "cd $BASE/hpc && sbatch --parsable --account=$ACCOUNT \
     --dependency=afterok:$ARRAY_ID \
     --export=ALL,BASE=\$HOME/$BASE aggregate.sbat")
echo "   Aggregate job: $AGG_ID (afterok:$ARRAY_ID)"

echo
echo "Monitor:   ssh $HOST squeue -u \$USER"
echo "Logs:      ssh $HOST 'ls $BASE/hpc/*.log'"
echo "Fetch:     bash hpc/fetch_results.sh"
