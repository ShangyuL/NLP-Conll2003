#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
STAMP=$(date +%Y%m%d_%H%M%S)
LOG="logs/sweep_${STAMP}_master.log"
mkdir -p logs
echo "Starting sweep at $(date), logging to ${LOG}"
nohup python scripts/run_sweep.py > "${LOG}" 2>&1 &
echo "PID=$!"
echo "Monitor: tail -f ${LOG}"
echo "Per-run logs: logs/sweep_${STAMP}/"
