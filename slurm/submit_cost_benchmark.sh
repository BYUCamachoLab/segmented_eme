#!/bin/bash
# The per-wavelength costs of Table III with the default factorization (MKL PARDISO): one wavelength of each run
# family the paper uses, on one node (15 MPI ranks x 8 threads; at 10 nm also 60 x 1), rerunning the first wavelength of a production file
# (so each result can also be checked against it: python runs/... compare, or analysis/cost.py's table).
# Run from the repository root after the production runs:  bash slurm/submit_cost_benchmark.sh [--dry-run]
# Logs: runs/logs/cost-bench_<job>.out (read by analysis/cost.py); results: runs/seg_eme_bench/<ranks>x<threads>/.
# The 10 nm runs are also timed as 60 ranks x 1 thread: there ARPACK's own (single-threaded) vector work is about as
# large as the solves, so threads per rank buy wall time but not core-hours.
set -euo pipefail
DRY=; [ "${1:-}" = --dry-run ] && DRY=1
mkdir -p runs/logs
# name, time limit (min), ranks, threads per rank, memory per CPU (GB)
for spec in "bend100_constant_full_c120_f0.02_w1.500 60 15 8 2" "bend100_constant_full_c240_f0.02_w1.500 60 15 8 2" \
            "bend100_constant_full_c120_f0.01_w1.500 180 15 8 2" "bend100_constant_full_c240_f0.01_w1.500 300 15 8 2" \
            "turn30_constant_full_c120_f0.02_w1.450 60 15 8 2" "turn30_constant_full_c240_f0.02_w1.450 60 15 8 2" \
            "bend100_constant_arithmetic_c120_f0.02_w1.500 30 15 8 2" \
            "bend100_fit_full_c120_f0.02_w1.500 60 15 8 2" "bend100_fit_full_c240_f0.02_w1.500 60 15 8 2" \
            "bend100_constant_full_c120_f0.01_w1.500 150 60 1 6" "bend100_constant_full_c240_f0.01_w1.500 240 60 1 6"; do
    set -- $spec
    RANKS=$3; THREADS=$4; MEM=$5
    ref=runs/seg_eme/$1.npz
    out=runs/seg_eme_bench/${RANKS}x${THREADS}; mkdir -p $out
    args=$(PYTHONPATH=src python - "$ref" "$out/$1.npz" <<'EOF'
import json, sys
import numpy as np
with np.load(sys.argv[1], allow_pickle=True) as d:
    st = json.loads(str(d["settings"]))
    wl = float(np.ravel(d["wavelengths"])[0])
a = ["--radius", st["radius"], "--num-cells", st["num_cells"], "--num-modes", st["num_modes"], "--n-guess",
     st["n_guess"], "--ln-model", st["ln_model"], "--materials", st["materials"], "--fit-band", *st["fit_band"],
     "--ln-index", *[repr(v) for v in st["ln_index"]], "--x-inner", st["x_inner"], "--x-outer", st["x_outer"],
     "--y-min", st["y_min"], "--y-max", st["y_max"], "--pml", st["pml"], "--fine", st["fine"], "--coarse",
     st["coarse"], "--wavelengths", f"{wl:.3f}", "--out", sys.argv[2]] + (["--turn"] if st["turn"] else [])
print(" ".join(str(v) for v in a))
EOF
)
    cmd=(sbatch --parsable --job-name=cost-bench --nodes=1 --ntasks=$RANKS --cpus-per-task=$THREADS --mem-per-cpu=${MEM}G
         --time=$2 --output=runs/logs/cost-bench_%j.out slurm/run_bend_mpi.sbatch $args)
    if [ -n "$DRY" ]; then echo "${cmd[*]}"; else echo "$("${cmd[@]}") $1"; fi
done
