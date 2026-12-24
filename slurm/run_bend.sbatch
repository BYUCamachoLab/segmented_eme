#!/bin/bash
# One EME run of the TFLN bend on one node, as a pool of processes (python -m tfln_bend.run_bend); arguments go to the
# script, --processes is filled in. For more cells at once, across nodes, use run_bend_mpi.sbatch.
#     sbatch slurm/run_bend.sbatch --radius 100 --num-cells 120 --wavelengths 1.50 1.55 --out runs/seg_eme/x.npz
# As a job array (submit_paper_runs.sh --pool): EME_CHUNKS holds each task's wavelengths ("w1 w2|w3 w4|..."), and task
# i writes chunk i to ${EME_OUT_PREFIX}_w<first wavelength>.npz.
# Sizing, 32 processes, full tensor, 30 modes: ~2.3 GB per process at 20 nm (128 GB), ~9 GB at 10 nm (480 GB); a
# wavelength takes about ceil(cells / 32) cell solves, ~4-5 min each at 20 nm and ~20-25 min at 10 nm on a busy node.
# Diagonal tensors are several times cheaper (2N unknowns).
# The module and environment lines are specific to BYU's Office of Research Computing; elsewhere, activate any Python
# environment with the repository's dependencies (environment.yml, or pip install -e . from the repository root).
#SBATCH --job-name=seg-eme
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=runs/logs/seg-eme_%j.out
set -euo pipefail
module load miniforge3
eval "$(mamba shell hook --shell bash)"
set +u; mamba activate "${PY_ENV:-segmented-eme}"; set -u
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$SLURM_SUBMIT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
args=("$@")
if [ -n "${EME_CHUNKS:-}" ]; then
    IFS='|' read -ra chunks <<< "$EME_CHUNKS"
    read -ra wls <<< "${chunks[$SLURM_ARRAY_TASK_ID]}"
    args+=(--wavelengths "${wls[@]}" --out "${EME_OUT_PREFIX}_w${wls[0]}.npz")
fi
# EME_THREADS MKL threads per process (PARDISO's solves); processes = cpus / threads.
THREADS=${EME_THREADS:-1}
echo "host=$(hostname) cpus=$SLURM_CPUS_PER_TASK threads=$THREADS start=$(date -Is) args: ${args[*]}"
python -u -m tfln_bend.run_bend --processes $(( SLURM_CPUS_PER_TASK / THREADS )) --threads "$THREADS" "${args[@]}"
echo "end=$(date -Is)"
