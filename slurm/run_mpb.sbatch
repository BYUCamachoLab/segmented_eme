#!/bin/bash
# The MPB references (references/mpb/*.py), one process per solve. Usage, from the repository root:
#     sbatch --mem=96G --time=03:00:00 slurm/run_mpb.sbatch straight_index.py --parts models,exact,dispersive \
#         --out runs/mpb/straight_index.jsonl
#     sbatch slurm/run_mpb.sbatch bent_index.py --resolutions 32 48 64 --out runs/mpb/bent_index.jsonl
# The module and environment lines are specific to BYU's Office of Research Computing.
#SBATCH --job-name=mpb-ref
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=runs/logs/mpb-ref_%j.out
set -euo pipefail
module load miniforge3
eval "$(mamba shell hook --shell bash)"
set +u; mamba activate "${PY_ENV:-photonics}"; set -u
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONPATH="$SLURM_SUBMIT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
script=$1; shift
mkdir -p runs/mpb
python -u "references/mpb/$script" --workers "$SLURM_CPUS_PER_TASK" "$@"
