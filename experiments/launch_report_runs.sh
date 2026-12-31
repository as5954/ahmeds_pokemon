#!/bin/bash
# Start the report's remaining experiments, each in its own detached tmux session.
#
#     bash experiments/launch_report_runs.sh priority1      # baselines + separate
#     bash experiments/launch_report_runs.sh priority2      # slot_typebot + seed 44 of shared and slot
#     bash experiments/launch_report_runs.sh v1             # optional motivation run
#     bash experiments/launch_report_runs.sh move_order     # move-order test (evaluation only, ~1 h)
#     bash experiments/launch_report_runs.sh extra_seeds    # seeds 45 and 46 of all four conditions
#     bash experiments/launch_report_runs.sh untied1m       # Untied to 1M decisions, seeds 42-46
#     bash experiments/launch_report_runs.sh untied1m_resume       # continue it after a stop
#     bash experiments/launch_report_runs.sh move_order_untied1m   # its move-order test, after training
#     bash experiments/launch_report_runs.sh untied2m       # continue Untied to 2M in a copy (also resumes it)
#     bash experiments/launch_report_runs.sh move_order_untied2m   # move-order test on the 2M policies
#     bash experiments/launch_report_runs.sh all            # everything above at once
#     bash experiments/launch_report_runs.sh separate slot_typebot   # any list of groups
#     DRY_RUN=1 bash experiments/launch_report_runs.sh all  # show what would start
#
# Groups: baselines, separate, slot_typebot, seed44 (shared44 + slot44), v1, move_order,
# extra_seeds (shared4546, separate4546, slot4546, typebot4546: seeds 45 and 46 added to
# the existing run folders with --resume).
# The command each session runs is saved to runs/experiments/launch/<session>.sh
# and its console output to runs/experiments/launch/<session>.log.
# Every session closes itself when its run finishes (training runs also when they
# fail, after emailing the error); a failed baselines session stays open.
#
# Email when a run finishes: put the SMTP settings in a file only you can read,
# and every session loads it (nothing secret appears on a command line):
#     nano ~/.smtp_env      # two lines: export SMTP_USER='...'  export SMTP_PASSWORD='...'
#     chmod 600 ~/.smtp_env
#
# Settings (environment variables): NOTIFY_EMAIL, SMTP_ENV_FILE (~/.smtp_env),
# NICE (0), SHARED_RUN, SEPARATE_RUN, SLOT_RUN, TYPEBOT_RUN (the existing run folders
# that extra seeds are added to), UNTIED_RUN (the untied1m folder to resume or test;
# default: the newest runs/experiments/untied1m_*), UNTIED2M_RUN (the copy untied2m
# trains in; default: runs/experiments/untied2m_<same timestamp as UNTIED_RUN>).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
EMAIL="${NOTIFY_EMAIL:-spf35@bath.ac.uk}"
SMTP_ENV_FILE="${SMTP_ENV_FILE:-$HOME/.smtp_env}"
NICE="${NICE:-0}"
SHARED_RUN="${SHARED_RUN:-runs/experiments/shared_20261208_155856}"
SLOT_RUN="${SLOT_RUN:-runs/experiments/slot_20261208_165622}"
SEPARATE_RUN="${SEPARATE_RUN:-runs/experiments/separate_20261218_144646}"
TYPEBOT_RUN="${TYPEBOT_RUN:-runs/experiments/slot_typebot_20261218_144651}"
EXTRA="--seeds 45 46 --full-eval-seeds 45 46"
UNTIED_RUN="${UNTIED_RUN:-$(ls -d runs/experiments/untied1m_2* 2>/dev/null | sort | tail -1 || true)}"
UNTIED2M_RUN="${UNTIED2M_RUN:-${UNTIED_RUN:+runs/experiments/untied2m_${UNTIED_RUN##*untied1m_}}}"
LAUNCH_DIR="runs/experiments/launch"
TRAIN="--total-decisions 1000000 --checkpoint-decisions 25000 --max-concurrent-battles 4"
FINISH="--notify-email $EMAIL --on-finish kill-session"

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 1; }
[ $# -gt 0 ] || usage

# Expand group names into sessions.
sessions=()
for group in "$@"; do
    case "$group" in
        priority1) sessions+=(baselines separate) ;;
        priority2) sessions+=(slot_typebot shared44 slot44) ;;
        all) sessions+=(baselines separate slot_typebot shared44 slot44 v1) ;;
        seed44) sessions+=(shared44 slot44) ;;
        extra_seeds) sessions+=(shared4546 separate4546 slot4546 typebot4546) ;;
        untied1m|untied1m_resume|move_order_untied1m|untied2m|move_order_untied2m) sessions+=("$group") ;;
        baselines|separate|slot_typebot|shared44|slot44|v1|move_order|shared4546|separate4546|slot4546|typebot4546) sessions+=("$group") ;;
        *) echo "Unknown group: $group" >&2; usage ;;
    esac
done
# Drop repeats (e.g. "priority1 separate"), keeping the order.
unique=()
for session in "${sessions[@]}"; do
    [[ " ${unique[*]} " == *" $session "* ]] || unique+=("$session")
done
sessions=("${unique[@]}")

# The command each session runs.
command_for() {
    case "$1" in
        baselines) echo "nice -n $NICE python -u experiments/run_baselines.py --launch-showdown --servers 2 --base-port 8500" ;;
        separate) echo "RUN_NAME=separate NICE=$NICE bash experiments/cluster_run.sh --architecture separate --seeds 42 43 44 --full-eval-seeds 42 43 44 $TRAIN --servers 5 --base-port 8300 $FINISH" ;;
        slot_typebot) echo "RUN_NAME=slot_typebot NICE=$NICE bash experiments/cluster_run.sh --architecture slot --opponent typebot --seeds 42 43 44 --full-eval-seeds 42 43 44 $TRAIN --servers 5 --base-port 8400 $FINISH" ;;
        shared44) echo "NICE=$NICE bash experiments/cluster_run.sh --architecture shared --seeds 44 --full-eval-seeds 44 $TRAIN --servers 2 --base-port 8600 --output $SHARED_RUN --resume $FINISH" ;;
        slot44) echo "NICE=$NICE bash experiments/cluster_run.sh --architecture slot --seeds 44 --full-eval-seeds 44 $TRAIN --servers 2 --base-port 8700 --output $SLOT_RUN --resume $FINISH" ;;
        move_order) echo "nice -n $NICE python -u experiments/run_move_order_test.py --launch-showdown --servers 4 --base-port 8900" ;;
        shared4546) echo "NICE=$NICE bash experiments/cluster_run.sh --architecture shared $EXTRA $TRAIN --servers 3 --base-port 9000 --output $SHARED_RUN --resume $FINISH" ;;
        separate4546) echo "NICE=$NICE bash experiments/cluster_run.sh --architecture separate $EXTRA $TRAIN --servers 3 --base-port 9100 --output $SEPARATE_RUN --resume $FINISH" ;;
        slot4546) echo "NICE=$NICE bash experiments/cluster_run.sh --architecture slot $EXTRA $TRAIN --servers 3 --base-port 9200 --output $SLOT_RUN --resume $FINISH" ;;
        typebot4546) echo "NICE=$NICE bash experiments/cluster_run.sh --architecture slot --opponent typebot $EXTRA $TRAIN --servers 3 --base-port 9300 --output $TYPEBOT_RUN --resume $FINISH" ;;
        untied1m) echo "RUN_NAME=untied1m NICE=$NICE bash experiments/cluster_run.sh --architecture untied --seeds 42 43 44 45 46 --full-eval-seeds 42 43 44 45 46 $TRAIN --servers 8 --base-port 9400 $FINISH" ;;
        untied1m_resume) echo "NICE=$NICE bash experiments/cluster_run.sh --architecture untied --seeds 42 43 44 45 46 --full-eval-seeds 42 43 44 45 46 $TRAIN --servers 8 --base-port 9400 --output $UNTIED_RUN --resume $FINISH" ;;
        move_order_untied1m) echo "nice -n $NICE python -u experiments/run_move_order_test.py --launch-showdown --servers 4 --base-port 8900 --run untied1m=$UNTIED_RUN --output runs/experiments/move_order_untied1m" ;;
        move_order_untied2m) echo "nice -n $NICE python -u experiments/run_move_order_test.py --launch-showdown --servers 4 --base-port 8900 --run untied2m=$UNTIED2M_RUN --output runs/experiments/move_order_untied2m" ;;
        untied2m) echo "{ [ -d $UNTIED2M_RUN ] || { echo 'Copying $UNTIED_RUN to $UNTIED2M_RUN'; cp -a $UNTIED_RUN $UNTIED2M_RUN; }; } && NICE=$NICE bash experiments/cluster_run.sh --architecture untied --seeds 42 43 44 45 46 --full-eval-seeds 42 43 44 45 46 --total-decisions 2000000 --checkpoint-decisions 25000 --max-concurrent-battles 4 --servers 8 --base-port 9400 --output $UNTIED2M_RUN --resume $FINISH" ;;
        v1) echo "RUN_NAME=v1 NICE=$NICE bash experiments/cluster_run.sh --architecture shared --reward legacy --legacy-features --seeds 42 43 --full-eval-seeds 42 43 $TRAIN --servers 4 --base-port 8800 $FINISH" ;;
    esac
}

# Check everything before starting anything.
problems=0
command -v tmux >/dev/null || { echo "tmux is not installed." >&2; problems=1; }
[ -f .venv/bin/activate ] || { echo "No .venv in $ROOT." >&2; problems=1; }
for session in "${sessions[@]}"; do
    if command -v tmux >/dev/null && tmux has-session -t "=$session" 2>/dev/null; then
        echo "A tmux session called '$session' already exists (tmux attach -t $session)." >&2
        problems=1
    fi
    case "$session" in
        shared44|shared4546) [ -d "$SHARED_RUN" ] || { echo "$SHARED_RUN not found (set SHARED_RUN)." >&2; problems=1; } ;;
        slot44|slot4546) [ -d "$SLOT_RUN" ] || { echo "$SLOT_RUN not found (set SLOT_RUN)." >&2; problems=1; } ;;
        separate4546) [ -d "$SEPARATE_RUN" ] || { echo "$SEPARATE_RUN not found (set SEPARATE_RUN)." >&2; problems=1; } ;;
        typebot4546) [ -d "$TYPEBOT_RUN" ] || { echo "$TYPEBOT_RUN not found (set TYPEBOT_RUN)." >&2; problems=1; } ;;
        untied1m)
            # One run of record: never start a second Untied run because of a result.
            if [ -n "$UNTIED_RUN" ] && [ -z "${NEW_UNTIED_RUN:-}" ]; then
                echo "$UNTIED_RUN already exists. To continue it: untied1m_resume." >&2
                echo "(Only if that folder is a failed start with no training: NEW_UNTIED_RUN=1.)" >&2
                problems=1
            fi ;;
        move_order_untied2m)
            # Only once every seed has finished at 2M: before that, the copy still holds
            # the 1M policy.pt and evaluation_final.json, which would be tested instead.
            [ -n "$UNTIED2M_RUN" ] && [ -d "$UNTIED2M_RUN" ] || { echo "No untied2m folder found (set UNTIED2M_RUN)." >&2; problems=1; }
            if [ -d "$UNTIED2M_RUN" ] && ! python3 - "$UNTIED2M_RUN" <<'PY'
import json, sys
from pathlib import Path
run = Path(sys.argv[1]); last = {}
for line in (run / "experiment_log.jsonl").read_text().splitlines() if (run / "experiment_log.jsonl").exists() else []:
    if line.strip():
        r = json.loads(line); last[r["seed"]] = r
seeds = [int(d.name[5:]) for d in run.glob("seed_*")]
ok = seeds and all(last.get(s, {}).get("status") == "completed" and (last[s].get("decisions") or 0) >= 2_000_000 for s in seeds)
sys.exit(0 if ok else 1)
PY
            then echo "$UNTIED2M_RUN has not finished every seed at 2M yet; wait for its email." >&2; problems=1; fi ;;
        untied1m_resume|move_order_untied1m|untied2m)
            [ -n "$UNTIED_RUN" ] && [ -d "$UNTIED_RUN" ] || { echo "No runs/experiments/untied1m_* folder found (set UNTIED_RUN)." >&2; problems=1; } ;;
    esac
done
# Showdown needs Node.js 22+. Sessions put the bundled Node first on PATH, so check
# the version they will actually get (the system one on this cluster is 18).
NODE_DIR="$ROOT/node-v22.20.0-linux-x64/bin"
node_version="$(PATH="$NODE_DIR:$PATH" node --version 2>/dev/null || echo none)"
node_major="${node_version#v}"; node_major="${node_major%%.*}"
if ! [[ "$node_major" =~ ^[0-9]+$ ]] || [ "$node_major" -lt 22 ]; then
    echo "Showdown needs Node.js 22 or later, but the sessions would use: $node_version" >&2
    echo "Unpack the bundled Node into the project folder:  tar -xJf node-v22.20.0-linux-x64.tar.xz" >&2
    problems=1
fi
[ -f "$SMTP_ENV_FILE" ] || echo "Note: $SMTP_ENV_FILE not found, so no emails will be sent (see the top of this script)."
if [ "$problems" -ne 0 ] && [ -z "${DRY_RUN:-}" ]; then
    echo "Nothing started." >&2
    exit 1
fi

[ -n "${DRY_RUN:-}" ] || mkdir -p "$LAUNCH_DIR"
for session in "${sessions[@]}"; do
    script="$LAUNCH_DIR/$session.sh"
    log="$LAUNCH_DIR/$session.log"
    command="$(command_for "$session")"
    if [ -n "${DRY_RUN:-}" ]; then
        echo "== $session (would run $script):"
        echo "   $command"
        continue
    fi
    cat > "$script" <<EOF
#!/bin/bash
# Started by experiments/launch_report_runs.sh on $(date '+%Y-%m-%d %H:%M:%S') on $(hostname)
cd "$ROOT"
[ -f "$SMTP_ENV_FILE" ] && . "$SMTP_ENV_FILE"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
export PATH="$ROOT/node-v22.20.0-linux-x64/bin:\$PATH"
source .venv/bin/activate
echo "[\$(date '+%Y-%m-%d %H:%M') on \$(hostname), Node \$(node --version 2>/dev/null || echo missing)]" | tee -a "$log"
$command 2>&1 | tee -a "$log"
status=\${PIPESTATUS[0]}
echo "[$session finished with exit code \$status at \$(date '+%Y-%m-%d %H:%M')]" | tee -a "$log"
# Success: the session closes. Failure: it stays open so the error can be read.
[ "\$status" -eq 0 ] && exit 0
exec bash
EOF
    tmux new-session -d -s "$session" "bash $ROOT/$script"
    echo "Started '$session'  (watch: tmux attach -t $session   log: $log)"
done
[ -n "${DRY_RUN:-}" ] && exit 0
echo
echo "Check progress with: python3 experiments/status.py"
echo "Detach from a session with Ctrl-b then d."
