#!/bin/bash
# Every EME run behind the paper's results, submitted as Slurm job arrays: one array per run family, cell count and
# mesh; each array task runs a few wavelengths (at least ~TARGET_MIN of work, as the cluster asks of short jobs).
# Run from the repository root:
#     bash slurm/submit_paper_runs.sh [production|cell_sweep|biaxial|mode_count|all] [--pool] [--superlu] [--max-nodes N] [--dry-run]
#   production   the S-parameters and their extrapolation: 120 and 240 cells, 20 and 10 nm meshes
#   cell_sweep   the interface comparison (analysis/interfaces.py): 30, 60 and 480 cells at 1.55 um, 20 nm mesh
#   biaxial      the R = 30 um turn in the biaxial test film (tfln_bend.biaxial): 120 and 240 cells at 20 nm, and 120
#                cells at 10 nm for the mesh correction
#   mode_count   both x-cut structures with 45 and 60 modes per cell instead of 30 (120 cells, 20 nm mesh), as the
#                families <family>_m45 and <family>_m60; the biaxial turn with 45 modes, a wider window, a thicker PML
#   (default)    MPI (slurm/run_bend_mpi.sbatch) with MKL PARDISO, one rank per cell up to --max-nodes nodes
#                (default 2): at 20 nm 15 ranks x 8 threads per node, at 10 nm 60 ranks x 1 thread (there ARPACK's
#                single-threaded vector work is as large as the solves, so threads cost core-hours). Measured on
#                the R = 100 um bend, full tensor, one wavelength, one node (slurm/submit_cost_benchmark.sh):
#                120 cells at 20 nm 241 s (8.0 core-hours), 240 cells 519 s (17.3); 120 cells at 10 nm 2938 s as
#                60 x 1 (49 core-hours) or 2622 s as 15 x 8 (87). Faster still on more nodes, at more core-hours
#                (120 cells, 20 nm: 151 s on 2 nodes as 60 x 4, 107 s on 4 nodes as 120 x 4).
#   --pool       one node as a pool of processes (slurm/run_bend.sbatch)
#   --superlu    SciPy's SuperLU, single-threaded, as in the paper's production runs (1359 s, 12.1 core-hours on 32
#                processes for the case above; 330 s on 2 nodes x 60 ranks over MPI); the two agree to ~1e-8 or better
# Results: runs/seg_eme/<family>_c<cells>_f<fine>_w<first wavelength>.npz; analysis/ reads them by family.
# Either way each cell is solved once, and the results do not depend on how the cells are split.
#
# Families (all 30 modes per cell; 20 nm mesh with coarse 0.1 um, 10 nm mesh with coarse 0.05 um):
#   bend100_constant_full        R = 100 um 90 degree bend, constant indices at 1.55 um, full LN tensor
#   bend100_constant_arithmetic  the same with the diagonal (arithmetic) tensor, which drops eps_su
#   bend100_table_full           Sellmeier indices at each wavelength (the S-parameters for the cavity model)
#   bend100_fit_full             the Lorentzian band fit of the dispersive FDTD reference (1.50-1.60 um)
#   turn30_constant_full         R = 30 um 180 degree turn (strong TE0 -> TM0 conversion), constant indices
#   turn30_constant_arithmetic   the same, diagonal tensor
#   turn30_control               control crystal: LN with n_e in both in-plane directions, so no eps_su
#   turn30_fit_full              the Lorentzian band fit of the dispersive FDTD reference (1.45-1.60 um)
#   turn30_biaxial_full          the turn in the biaxial KNbO3 film, constant indices
set -euo pipefail
SECTION=all; DRY=; BACKEND=mpi; MAX_NODES=2; FACTORIZATION=pardiso
while [ $# -gt 0 ]; do case $1 in
    --dry-run) DRY=1 ;; --pool) BACKEND=pool ;; --max-nodes) MAX_NODES=$2; shift ;;
    --superlu) FACTORIZATION=superlu ;;
    production|cell_sweep|biaxial|mode_count|all) SECTION=$1 ;;
    *) echo "unknown argument $1" >&2; exit 1 ;; esac; shift; done
mkdir -p runs/seg_eme runs/logs
NO=$(PYTHONPATH=src python3 -c "from tfln_bend.materials import constant_indices as c; print(repr(c()['ln_o']))")
NE=$(PYTHONPATH=src python3 -c "from tfln_bend.materials import constant_indices as c; print(repr(c()['ln_e']))")

# One cell's solve in hours on a busy node, and memory per worker (rank or process) in GB, by mesh; [fine,full] is
# the full tensor (4N unknowns, plus the left eigenvectors), [fine,diag] the mirror-symmetric cells (diagonal model,
# control crystal). Measured with slurm/submit_cost_benchmark.sh (PARDISO) and the production runs (SuperLU).
NODE_MEM=480; NODE_CORES=128        # usable per node (BYU m12: 128 cores, 512 GB)
if [ $FACTORIZATION = pardiso ]; then
    declare -A T_CELL=([0.02,full]=0.012 [0.01,full]=0.45 [0.02,diag]=0.002 [0.01,diag]=0.06)
    declare -A MEM=([0.02,full]=2 [0.01,full]=4 [0.02,diag]=2 [0.01,diag]=3)
    declare -A THREADS=([0.02]=8 [0.01]=1)          # threads per rank, by mesh
    declare -A RANKS_PER_NODE=([0.02]=15 [0.01]=60) # the most efficient layouts measured
else
    declare -A T_CELL=([0.02,full]=0.1 [0.01,full]=0.4 [0.02,diag]=0.015 [0.01,diag]=0.06)
    declare -A MEM=([0.02,full]=4 [0.01,full]=12 [0.02,diag]=2 [0.01,diag]=6)
    declare -A THREADS=([0.02]=1 [0.01]=1)
    declare -A RANKS_PER_NODE=([0.02]=60 [0.01]=60) # bandwidth bound: a 20 nm full-tensor cell took ~110 s alone,
fi                                                  # 150-330 s with 60 ranks per node and 230-460 s with 120
POOL_CORES=32; [ $FACTORIZATION = pardiso ] && POOL_CORES=120     # cores per task with --pool
TARGET_MIN=0.5                      # hours of work per array task, at least

wls() { python3 -c "import numpy as np; print(' '.join(f'{w:.3f}' for w in np.round(np.arange($1, $2 + 1e-9, $3), 3)))"; }

submit() {   # submit FAMILY CELLS FINE "WAVELENGTHS" ARGS...
    local family=$1 cells=$2 fine=$3 wavelengths=($4); shift 4
    local kind=full coarse
    [[ $family == *arithmetic* || $family == *control* ]] && kind=diag
    if [ "$fine" = 0.01 ]; then coarse=0.05; else coarse=0.1; fi
    local t_cell=${T_CELL[$fine,$kind]} mem=${MEM[$fine,$kind]} threads=${THREADS[$fine]}
    # Workers, nodes and resources per task.
    local workers nodes resources script per_node=${RANKS_PER_NODE[$fine]}
    (( NODE_MEM / mem < per_node )) && per_node=$(( NODE_MEM / mem ))
    (( NODE_CORES / threads < per_node )) && per_node=$(( NODE_CORES / threads ))
    if [ $BACKEND = mpi ]; then
        workers=$(( cells < MAX_NODES * per_node ? cells : MAX_NODES * per_node ))
        nodes=$(( (workers + per_node - 1) / per_node ))
        resources=(--nodes=$nodes --ntasks=$workers --cpus-per-task=$threads
                   --mem-per-cpu=$(( (mem + threads - 1) / threads ))G)
        script=slurm/run_bend_mpi.sbatch
    else
        workers=$(( POOL_CORES / threads )); nodes=1
        resources=(--nodes=1 --ntasks=1 --cpus-per-task=$POOL_CORES --mem=$(( workers * mem ))G)
        script=slurm/run_bend.sbatch
    fi
    # Wavelengths per task: enough for TARGET_MIN hours; the time limit is three times the estimate plus 30 min.
    local plan
    mapfile -t plan < <(python3 -c "
import math, numpy as np
w = '${wavelengths[*]}'.split()
per_wl = math.ceil($cells / $workers) * $t_cell + 0.02
k = max(1, math.ceil($TARGET_MIN / per_wl))
parts = np.array_split(w, math.ceil(len(w) / k))
print(math.ceil(60 * (3 * max(len(p) for p in parts) * per_wl + 0.5)))
print('|'.join(' '.join(p) for p in parts))")
    local minutes=${plan[0]} chunks=${plan[1]}
    local ntasks=$(( $(tr -cd '|' <<< "$chunks" | wc -c) + 1 ))
    local prefix=runs/seg_eme/${family}_c${cells}_f${fine}
    local cmd=(sbatch --parsable --array=0-$((ntasks - 1)) "${resources[@]}" --time=$minutes
               --job-name="${family:0:20}" --output=runs/logs/seg-eme_%A_%a.out
               "--export=ALL,EME_CHUNKS=$chunks,EME_OUT_PREFIX=$prefix,EME_THREADS=$threads"
               $script --num-cells "$cells" --fine "$fine" --coarse "$coarse" --factorization $FACTORIZATION "$@")
    if [ -n "$DRY" ]; then
        echo "# $prefix: $ntasks tasks x $workers workers x $threads threads on $nodes node(s), ${minutes} min limit; chunks: $chunks"
        echo "${cmd[*]}"
    else
        echo "$("${cmd[@]}") $prefix $ntasks tasks: $chunks"
    fi
}

BEND21=$(wls 1.50 1.60 0.005); BEND11=$(wls 1.50 1.60 0.01); BEND3="1.500 1.550 1.600"
TURN16=$(wls 1.45 1.60 0.01); TURN4=$(wls 1.45 1.60 0.05); TURN11=$(wls 1.50 1.60 0.01); CONTROL14=$(wls 1.45 1.58 0.01)
R100=(--radius 100); R30=(--radius 30 --turn)

if [[ $SECTION == production || $SECTION == all ]]; then
for model in full; do
    for mats in constant table; do
        submit bend100_${mats}_$model 120 0.02 "$BEND21" "${R100[@]}" --materials $mats --ln-model $model
        submit bend100_${mats}_$model 240 0.02 "$BEND21" "${R100[@]}" --materials $mats --ln-model $model
        submit bend100_${mats}_$model 120 0.01 "$BEND11" "${R100[@]}" --materials $mats --ln-model $model
        submit bend100_${mats}_$model 240 0.01 "$BEND3" "${R100[@]}" --materials $mats --ln-model $model
    done
done
for cells in 120 240; do
    submit bend100_constant_arithmetic $cells 0.02 "$BEND11" "${R100[@]}" --materials constant --ln-model arithmetic
    submit bend100_fit_full $cells 0.02 "$BEND21" "${R100[@]}" --materials fit --fit-band 1.50 1.60
    submit turn30_constant_full $cells 0.02 "$TURN16" "${R30[@]}" --materials constant
    submit turn30_constant_full $cells 0.01 "$TURN11" "${R30[@]}" --materials constant
    submit turn30_constant_arithmetic $cells 0.02 "$TURN16" "${R30[@]}" --materials constant --ln-model arithmetic
    submit turn30_control $cells 0.02 "$TURN16" "${R30[@]}" --materials constant --ln-index "$NE" "$NE" "$NO"
    submit turn30_control $cells 0.01 "$CONTROL14" "${R30[@]}" --materials constant --ln-index "$NE" "$NE" "$NO"
    submit turn30_fit_full $cells 0.02 "$TURN16" "${R30[@]}" --materials fit --fit-band 1.45 1.60
    submit turn30_fit_full $cells 0.01 "$TURN11" "${R30[@]}" --materials fit --fit-band 1.45 1.60
done
submit bend100_constant_arithmetic 120 0.01 "$BEND11" "${R100[@]}" --materials constant --ln-model arithmetic
fi

if [[ $SECTION == cell_sweep || $SECTION == all ]]; then
# With 120 and 240 cells from the production runs, these give 30-480 cells at 1.55 um for the interface methods
# (projection, plain mode matching, polar correction; the last two only on the mirror-symmetric families).
for cells in 30 60 480; do
    submit turn30_control $cells 0.02 "1.550" "${R30[@]}" --materials constant --ln-index "$NE" "$NE" "$NO"
    submit turn30_constant_arithmetic $cells 0.02 "1.550" "${R30[@]}" --materials constant --ln-model arithmetic
    submit turn30_constant_full $cells 0.02 "1.550" "${R30[@]}" --materials constant
    submit bend100_constant_arithmetic $cells 0.02 "1.550" "${R100[@]}" --materials constant --ln-model arithmetic
    submit bend100_constant_full $cells 0.02 "1.550" "${R100[@]}" --materials constant --ln-model full
done
fi

if [[ $SECTION == biaxial || $SECTION == all ]]; then
for cells in 120 240; do
    submit turn30_biaxial_full $cells 0.02 "$TURN16" "${R30[@]}" --materials constant --biaxial
done
# The mesh correction, at 120 cells (as for the bend): the spectra are smooth, so four wavelengths are enough.
submit turn30_biaxial_full 120 0.01 "$TURN4" "${R30[@]}" --materials constant --biaxial
fi

if [[ $SECTION == mode_count || $SECTION == all ]]; then
for modes in 45 60; do
    submit bend100_constant_full_m$modes 120 0.02 "$BEND3" "${R100[@]}" --materials constant --num-modes $modes
    submit turn30_constant_full_m$modes 120 0.02 "$BEND3" "${R30[@]}" --materials constant --num-modes $modes
done
# The biaxial turn with 45 modes, then also with a wider window and with a thicker PML.
BIAX45=("${R30[@]}" --materials constant --biaxial --num-modes 45)
submit turn30_biaxial_full_m45 120 0.02 "1.450 1.530 1.600" "${BIAX45[@]}"
submit turn30_biaxial_full_m45_window 120 0.02 "1.450 1.530 1.600" "${BIAX45[@]}" --x-outer 11 --x-inner 5
submit turn30_biaxial_full_m45_pml2 120 0.02 "1.450 1.530 1.600" "${BIAX45[@]}" --pml 2
fi
