#!/bin/bash
# Run experiments/run_scale.py on a cluster, in a fresh timestamped output folder.
#
# Slurm (preferred; the job keeps running after you log out):
#     sbatch experiments/cluster_run.sh --seeds 42 43 44 45 --servers 5 --full-eval-seeds 42 43 44 45
# Without Slurm (on a machine you are allowed to run long jobs on):
#     nohup bash experiments/cluster_run.sh --seeds 42 > nohup.out 2>&1 &
#
# Any arguments are passed on to run_scale.py. --launch-showdown and --output
# are added here. RUN_NAME=my_name changes the folder name prefix.
#
# Edit these to match your cluster (partition/account names: see its docs).
#SBATCH --job-name=pokemon-ppo
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=spf35@bath.ac.uk
##SBATCH --partition=CHANGE_ME
##SBATCH --account=CHANGE_ME

set -euo pipefail

# sbatch runs a copy of this script, so locate the project from the submit dir.
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$ROOT"

# Use the bundled Node 22 if it was unpacked (see setup steps).
if [ -d "$ROOT/node-v22.20.0-linux-x64/bin" ]; then
    export PATH="$ROOT/node-v22.20.0-linux-x64/bin:$PATH"
fi
# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"

# The models are tiny: extra math-library threads per process only add CPU load.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# Training is CPU-only; hiding the GPU stops PyTorch probing an incompatible driver.
export CUDA_VISIBLE_DEVICES=""

OUTPUT="runs/experiments/${RUN_NAME:-run}_$(date +%Y%m%d_%H%M%S)"
<<<<<<< HEAD
=======
# An --output among the arguments (e.g. adding seeds to an existing run) wins,
# because argparse keeps the last one; show that folder, not the default.
args=("$@")
for ((i = 0; i < ${#args[@]} - 1; i++)); do
    [ "${args[i]}" = "--output" ] && OUTPUT="${args[i + 1]}"
done
>>>>>>> Full_logs-with-new-arch
echo "Host: $(hostname)  Node: $(node --version)  Output: $OUTPUT"

# CPU priority: 19 = lowest (other users' work goes first), 0 = normal.
# Override with NICE=0 when the machine is busy and the run must keep pace.
exec nice -n "${NICE:-19}" python -u experiments/run_scale.py --launch-showdown --output "$OUTPUT" "$@"
