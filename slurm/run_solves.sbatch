#!/bin/bash
# Mode solves behind the cross-section figures: a module of analysis/ with its arguments; --workers is filled in.
#     sbatch slurm/run_solves.sbatch analysis.mpb_validation --solve     (80 solves, ~30 min on 16 cores)
#     sbatch --cpus-per-task=1 --mem=32G --time=00:30:00 slurm/run_solves.sbatch analysis.cell_modes
# The module and environment lines are specific to BYU's Office of Research Computing; elsewhere, activate any Python
# environment with the repository's dependencies (environment.yml, or pip install -e . from the repository root).
#SBATCH --job-name=seg-eme-solves
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=runs/logs/solves_%j.out
set -euo pipefail
module load miniforge3
eval "$(mamba shell hook --shell bash)"
set +u; mamba activate "${PY_ENV:-segmented-eme}"; set -u
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:$SLURM_SUBMIT_DIR${PYTHONPATH:+:$PYTHONPATH}"
module_name=$1; shift
extra=()
if [ "$#" -gt 0 ] && [[ " $* " == *" --solve "* ]]; then extra=(--workers "$SLURM_CPUS_PER_TASK"); fi
echo "host=$(hostname) cpus=$SLURM_CPUS_PER_TASK start=$(date -Is) module=$module_name args: $*"
python -u -m "$module_name" "$@" "${extra[@]}"
echo "end=$(date -Is)"
