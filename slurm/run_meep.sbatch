#!/bin/bash
# One FDTD reference run (references/meep/*.py) under MPI. Usage, from the repository root:
#     sbatch --nodes=2 --ntasks-per-node=128 --mem=300G --time=24:00:00 slurm/run_meep.sbatch turn.py \
#         --radius 30 --resolution 30 --decay-threshold 1e-4 --out runs/meep/turn_R30_res30.npz
# Sizes used for the paper (Meep built with NanoComp/meep#3293 and a faster connect_the_chunks; 128 ranks per node):
#   turn.py at 20 / 30 / 40 px/um: 1 / 2 / 4 nodes, 3 / 8 / 13 h (dispersive; constant-index runs are faster)
#   bend.py at 20 px/um: 1 node (constant, PML); at 30 px/um: 4 nodes (constant, PML) or 8 nodes (dispersive, Absorber),
#   15-40 h
#   bloch_cells.py: tilted cells 32 ranks, 3-4 h per wavelength (dispersive); axis-aligned cells 4 ranks, minutes
# The module and environment lines are specific to BYU's Office of Research Computing.
#SBATCH --job-name=meep-ref
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --constraint=ib
#SBATCH --output=runs/logs/meep-ref_%j.out
set -euo pipefail
module load miniforge3
eval "$(mamba shell hook --shell bash)"
set +u; mamba activate "${MEEP_ENV:-photonics-meepdev}"; set -u
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONPATH="$SLURM_SUBMIT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
script=$1; shift
echo "nodes=$SLURM_JOB_NODELIST ntasks=$SLURM_NTASKS start=$(date -Is) script=$script args: $*"
# -m mpi4py: an exception on any rank aborts the whole job instead of leaving the ranks waiting for each other.
mpirun -np "$SLURM_NTASKS" python -u -m mpi4py "references/meep/$script" "$@" 2>&1 \
    | grep --line-buffered -vE "^(Meep progress|on time step|field decay)" || true
echo "end=$(date -Is)"
