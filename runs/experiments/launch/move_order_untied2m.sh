#!/bin/bash
# Started by experiments/launch_report_runs.sh on 2026-12-31 21:29:23 on ogg
cd "/homes/spf35/ahmed_pokemon"
[ -f "/homes/spf35/.smtp_env" ] && . "/homes/spf35/.smtp_env"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
export PATH="/homes/spf35/ahmed_pokemon/node-v22.20.0-linux-x64/bin:$PATH"
source .venv/bin/activate
echo "[$(date '+%Y-%m-%d %H:%M') on $(hostname), Node $(node --version 2>/dev/null || echo missing)]" | tee -a "runs/experiments/launch/move_order_untied2m.log"
nice -n 0 python -u experiments/run_move_order_test.py --launch-showdown --servers 4 --base-port 8900 --run untied2m=runs/experiments/untied2m_20261230_134119 --output runs/experiments/move_order_untied2m 2>&1 | tee -a "runs/experiments/launch/move_order_untied2m.log"
status=${PIPESTATUS[0]}
echo "[move_order_untied2m finished with exit code $status at $(date '+%Y-%m-%d %H:%M')]" | tee -a "runs/experiments/launch/move_order_untied2m.log"
# Success: the session closes. Failure: it stays open so the error can be read.
[ "$status" -eq 0 ] && exit 0
exec bash
