#!/bin/bash
# One EME run of the TFLN bend over MPI (python -m tfln_bend.run_bend --mpi): the cells are split into one contiguous
# block per rank, on any number of nodes, and each cell is solved once. With one rank per cell, a wavelength takes
# about one cell solve. Arguments go to the script.
#     sbatch --nodes=1 --ntasks=120 --mem-per-cpu=4G slurm/run_bend_mpi.sbatch --radius 100 --num-cells 120 \
#         --wavelengths 1.55 --out runs/seg_eme/x.npz
# As a job array (submit_paper_runs.sh, the default): EME_CHUNKS holds each task's wavelengths ("w1 w2|w3 w4|..."),
# and task i writes chunk i to ${EME_OUT_PREFIX}_w<first wavelength>.npz.
# Sizing per rank, full tensor, 30 modes: ~2.3 GB at 20 nm (ask 4G per CPU), ~9 GB at 10 nm (12G). The solves are
# memory-bandwidth bound, so spread the ranks: R = 100 um, 120 cells, 20 nm took 330 s per wavelength on 2 nodes x 60
# ranks and 463 s on 1 x 120 (a cell alone: ~110 s; the old 32-process run: 1359 s). Ranks exchange one cell's modes
# with their neighbour (~0.2 GB at 20 nm) per wavelength, so no fast interconnect is needed.
# --cpus-per-task sets MKL threads per rank for PARDISO's solves (default factorization).
# MPI comes from the Python environment (mpi4py with MPICH from conda-forge, environment.yml); the module and
# environment lines are specific to BYU's Office of Research Computing.
#SBATCH --job-name=seg-eme-mpi
#SBATCH --nodes=1
#SBATCH --ntasks=120
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=02:00:00
#SBATCH --output=runs/logs/seg-eme_%j.out
set -euo pipefail
module load miniforge3
eval "$(mamba shell hook --shell bash)"
set +u; mamba activate "${PY_ENV:-segmented-eme}"; set -u
cd "$SLURM_SUBMIT_DIR"
# MKL threads per rank (PARDISO's solves) = --cpus-per-task.
THREADS=${SLURM_CPUS_PER_TASK:-1}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
# MPICH 5 aborts when it finds both its launcher's PMI variables and Slurm's PMIx ones; mpirun (hydra) speaks PMI-1.
export MPIR_CVAR_PMI_VERSION=1
# On nodes without GPUs, MPICH's UCX transport logs "UCX ERROR cuDeviceGetCount ... initialization error" once per
# rank while probing for CUDA; it is harmless.
export PYTHONPATH="$SLURM_SUBMIT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
args=("$@")
if [ -n "${EME_CHUNKS:-}" ]; then
    IFS='|' read -ra chunks <<< "$EME_CHUNKS"
    read -ra wls <<< "${chunks[$SLURM_ARRAY_TASK_ID]}"
    args+=(--wavelengths "${wls[@]}" --out "${EME_OUT_PREFIX}_w${wls[0]}.npz")
fi
echo "host=$(hostname) nodes=$SLURM_JOB_NODELIST ranks=$SLURM_NTASKS threads=$THREADS start=$(date -Is) args: ${args[*]}"
mpirun -np "$SLURM_NTASKS" python -u -m tfln_bend.run_bend --mpi --threads "$THREADS" "${args[@]}"
echo "end=$(date -Is)"
