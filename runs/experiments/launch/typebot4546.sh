#!/bin/bash
# Started by experiments/launch_report_runs.sh on 2026-12-21 16:51:34 on ogg
cd "/homes/spf35/ahmed_pokemon"
[ -f "/homes/spf35/.smtp_env" ] && . "/homes/spf35/.smtp_env"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
export PATH="/homes/spf35/ahmed_pokemon/node-v22.20.0-linux-x64/bin:$PATH"
source .venv/bin/activate
echo "[$(date '+%Y-%m-%d %H:%M') on $(hostname), Node $(node --version 2>/dev/null || echo missing)]" | tee -a "runs/experiments/launch/typebot4546.log"
NICE=0 bash experiments/cluster_run.sh --architecture slot --opponent typebot --seeds 45 46 --full-eval-seeds 45 46 --total-decisions 1000000 --checkpoint-decisions 25000 --max-concurrent-battles 4 --servers 3 --base-port 9300 --output runs/experiments/slot_typebot_20261218_144651 --resume --notify-email spf35@bath.ac.uk --on-finish kill-session 2>&1 | tee -a "runs/experiments/launch/typebot4546.log"
status=${PIPESTATUS[0]}
echo "[typebot4546 finished with exit code $status at $(date '+%Y-%m-%d %H:%M')]" | tee -a "runs/experiments/launch/typebot4546.log"
# Success: the session closes. Failure: it stays open so the error can be read.
[ "$status" -eq 0 ] && exit 0
exec bash
