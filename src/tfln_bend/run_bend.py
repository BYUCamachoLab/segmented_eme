"""EME of the x-cut TFLN bend (or 180 degree turn): solve every cell's modes, join them, and save the run.

The path is cut into N cells of equal arc length (geometry.bend_cells). Each cell is the ridge cross-section
(cells.py) with the LN tensor rotated to the cell's midpoint heading and transformed to the bent frame of the cell's
mean curvature (segmented_eme.geometry.bend_transform), all on one grid, so the overlaps between neighbouring cells
are exact discrete products.

Every cell is solved once. The cells are split into contiguous blocks, one per worker; a worker solves its block in
order and joins neighbouring cells as it goes, and the interface between two blocks is computed from the last modes of
one block and the first modes of the next, handed over once both are solved. Two ways to run the workers:

- processes on one node (default, --processes N): the boundary modes come back to the parent, which joins the blocks;
- MPI ranks on any number of nodes (--mpi, launched by mpirun or srun): each rank sends its first cell's modes to the
  rank before it, and rank 0 gathers the cells and interfaces (small: N x N matrices for N modes) and writes the file.
  With one rank per cell, a wavelength takes about one cell's solve.

Both give the same file: a cell's modes do not depend on which worker solves it (with one thread per worker; MKL's
threaded solves can differ at round-off from run to run).

The sparse factorization is MKL PARDISO by default (--factorization superlu for SciPy's SuperLU; the two agree to
~1e-8 or better in the S-parameters). --threads sets MKL's threads per worker: PARDISO's solves use them, SuperLU and ARPACK do
not.

Output (segmented_eme.eme.save_run, one file for all wavelengths): the cells and interfaces of every wavelength, so the
cascade can be recomputed with any interface method, plus 'budgets' (JSON, per wavelength): where TE0's power goes
with the default projection interface (eme.budget), with and without the interfaces' reflections, and TE0's own
radiation along the path.

    python -m tfln_bend.run_bend --radius 30 --turn --num-cells 120 --wavelengths 1.50 1.55 --out out/turn.npz
    mpirun -np 120 python -m tfln_bend.run_bend --mpi --num-cells 120 --wavelengths 1.55 --out out/bend.npz
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from segmented_eme import ModeSolver, eme, set_threads
from segmented_eme.geometry import bend_transform
from segmented_eme.solver import DEFAULT_FACTORIZATION, FACTORIZATIONS
from segmented_eme.smoothing import sample_eps_mu

from . import biaxial
from . import cells as tc
from .geometry import bend_cells


def make_grid(st: dict):
    return tc.ridge_grid(st["fine"], st["coarse"], x_range=(-st["x_outer"], st["x_inner"]),
                         y_range=(st["y_min"], st["y_max"]), pml=st["pml"])


def solve_cell(st: dict, grid, cell, wavelength: float):
    """The modes of one bend cell, with their backward partners."""
    ln, oxide, clad = tc.materials(st["materials"], cell.heading, st["ln_model"], st["ln_index"],
                                   tuple(st["fit_band"]))
    xs = tc.ridge_cross_section(ln, oxide=oxide, cladding=clad)
    eps, mu = sample_eps_mu(xs, grid, wavelength=wavelength)
    eps, mu = bend_transform(eps, grid, cell.curvature), bend_transform(mu, grid, cell.curvature)
    solver = ModeSolver(grid, eps, mu)
    # Backward modes: the mirror image (free) for diagonal tensors, the left eigenvectors for the full tensor.
    return solver.solve(wavelength, st["num_modes"], st["n_guess"], backward=True,
                        factorization=st.get("factorization", DEFAULT_FACTORIZATION))


def block_edges(num_cells: int, workers: int) -> np.ndarray:
    """Edges of up to `workers` contiguous blocks of near-equal size covering the cells."""
    return np.linspace(0, num_cells, min(workers, num_cells) + 1).round().astype(int)


def solve_block(job):
    """Cells [start, stop) and the interfaces between them, solving each cell once.

    Returns (start, cells, interfaces, first modes, last modes, seconds): the first and last ModeSets (fields
    included) are what the neighbouring blocks need for the interfaces across block edges."""
    st, start, stop, wavelength, threads = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    set_threads(threads)
    grid = make_grid(st)
    path = bend_cells(st["radius"], st["num_cells"], turn=st["turn"])
    out_cells, out_ifaces, first, prev = [], [], None, None
    t0 = time.time()
    for k in range(start, stop):
        modes = solve_cell(st, grid, path[k], wavelength)
        if prev is not None:
            out_ifaces.append(eme.Interface.between(prev, modes))
        out_cells.append(eme.Cell.from_modes(modes, path[k].length, curvature=path[k].curvature,
                                             heading=path[k].heading))
        if first is None:
            first = modes
        prev = modes
    return start, out_cells, out_ifaces, first, prev, time.time() - t0


def assemble(num_cells: int, edges, blocks: dict, boundary: dict):
    """Cells and interfaces in path order from {start: (cells, interfaces)} and {block edge: interface}."""
    cells, ifaces = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        block_cells, block_ifaces = blocks[int(a)]
        cells += block_cells
        ifaces += block_ifaces
        if b < num_cells:
            ifaces.append(boundary[int(b)])
    return cells, ifaces


def run_wavelength(st: dict, wavelength: float, processes: int, threads: int = 1):
    """All cells and interfaces at one wavelength with a pool of processes on this node."""
    n = st["num_cells"]
    edges = block_edges(n, processes)
    jobs = [(st, int(a), int(b), wavelength, threads) for a, b in zip(edges[:-1], edges[1:])]
    blocks, boundary, times = {}, {}, []
    firsts, lasts = {}, {}            # boundary modes waiting for their neighbour, keyed by the block edge
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(solve_block, job) for job in jobs]
        for future in as_completed(futures):
            start, block_cells, block_ifaces, first, last, dt = future.result()
            stop = start + len(block_cells)
            blocks[start] = (block_cells, block_ifaces)
            times.append(dt)
            if start > 0:
                firsts[start] = first
            if stop < n:
                lasts[stop] = last
            for edge in [e for e in (start, stop) if e in firsts and e in lasts]:
                boundary[edge] = eme.Interface.between(lasts.pop(edge), firsts.pop(edge))
    cells, ifaces = assemble(n, edges, blocks, boundary)
    return cells, ifaces, times


def run_wavelength_mpi(st: dict, wavelength: float, comm, threads: int = 1):
    """All cells and interfaces at one wavelength over MPI: rank r solves block r, sends its first cell's modes to
    rank r - 1 and joins its last cell to rank r + 1's first. Returns the result on rank 0, None elsewhere."""
    n = st["num_cells"]
    edges = block_edges(n, comm.Get_size())
    rank, nblocks = comm.Get_rank(), len(edges) - 1
    result = None
    if rank < nblocks:
        start, block_cells, block_ifaces, first, last, dt = solve_block((st, int(edges[rank]), int(edges[rank + 1]),
                                                                         wavelength, threads))
        request = comm.isend(first, dest=rank - 1, tag=1) if rank > 0 else None
        boundary = None
        if rank < nblocks - 1:
            boundary = eme.Interface.between(last, comm.recv(source=rank + 1, tag=1))
        if request is not None:
            request.wait()
        result = (start, block_cells, block_ifaces, boundary, dt)
    gathered = comm.gather(result, root=0)
    if rank != 0:
        return None
    blocks, boundary, times = {}, {}, []
    for item in gathered:
        if item is None:
            continue
        start, block_cells, block_ifaces, iface, dt = item
        blocks[start] = (block_cells, block_ifaces)
        if iface is not None:
            boundary[start + len(block_cells)] = iface
        times.append(dt)
    cells, ifaces = assemble(n, edges, blocks, boundary)
    return cells, ifaces, times


def budgets(cells, ifaces, wavelength: float) -> dict:
    """TE0's power budget with the projection interface, with and without the interfaces' reflections."""
    res = {"project": eme.budget(cells, eme.cascade(cells, ifaces, wavelength, "project")),
           "project_forward": eme.budget(cells, eme.cascade(cells, ifaces, wavelength, "project", reflections=False)),
           "te0_radiation": eme.te0_radiation(cells, ifaces, wavelength)}
    return res


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--radius", type=float, default=100.0, help="bend radius R (um)")
    parser.add_argument("--turn", action="store_true", help="the 180 degree turn instead of the 90 degree bend")
    parser.add_argument("--num-cells", type=int, default=120)
    parser.add_argument("--wavelengths", type=float, nargs="+", default=[1.55], help="um")
    parser.add_argument("--num-modes", type=int, default=30, help="modes per cell")
    parser.add_argument("--n-guess", type=float, default=1.95, help="the effective index the eigensolver centres on")
    parser.add_argument("--ln-model", choices=tc.LN_MODELS, default="full",
                        help="'full' rotated LN tensor, or a diagonal stand-in without the s-u coupling")
    parser.add_argument("--materials", choices=tc.MATERIAL_MODELS, default="table",
                        help="'table' (Sellmeier at each wavelength), 'fit' (Lorentzian fit for --fit-band, as the "
                             "dispersive FDTD reference) or 'constant' (indices at 1.55 um)")
    parser.add_argument("--fit-band", type=float, nargs=2, default=[1.5, 1.6], help="band (um) of the 'fit' model")
    parser.add_argument("--ln-index", type=float, nargs=3, default=list(tc.LN_INDEX),
                        help="LN (n_x, n_y, n_z) in the chip frame for --materials constant (default x-cut)")
    parser.add_argument("--biaxial", action="store_true",
                        help="the biaxial test film of tfln_bend.biaxial (KNbO3, all six tensor elements nonzero) in "
                             "place of LN; needs --materials constant")
    parser.add_argument("--x-inner", type=float, default=3.0, help="domain edge on the centre-of-curvature side (um)")
    parser.add_argument("--x-outer", type=float, default=8.0, help="domain edge on the outer side (um)")
    parser.add_argument("--y-min", type=float, default=-2.3, help="domain bottom (um)")
    parser.add_argument("--y-max", type=float, default=2.6, help="domain top (um)")
    parser.add_argument("--pml", type=float, default=1.0, help="PML thickness (um)")
    parser.add_argument("--fine", type=float, default=0.02, help="grid spacing over the ridge and slab (um)")
    parser.add_argument("--coarse", type=float, default=0.08, help="largest grid spacing (um)")
    parser.add_argument("--processes", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")),
                        help="worker processes on this node (ignored with --mpi)")
    parser.add_argument("--mpi", action="store_true",
                        help="one worker per MPI rank (mpirun -np R ...); rank 0 writes the output")
    parser.add_argument("--threads", type=int, default=1, help="MKL threads per worker (PARDISO's solves)")
    parser.add_argument("--factorization", choices=FACTORIZATIONS, default=DEFAULT_FACTORIZATION,
                        help="sparse LU of the shift-invert eigensolver: MKL PARDISO or SciPy's SuperLU")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.biaxial:
        if args.materials != "constant":
            parser.error("--biaxial needs --materials constant")
        args.ln_index = biaxial.chip_tensor().tolist()
    st = dict(radius=args.radius, turn=args.turn, num_cells=args.num_cells, num_modes=args.num_modes,
              n_guess=args.n_guess, ln_model=args.ln_model, materials=args.materials, fit_band=list(args.fit_band),
              ln_index=list(args.ln_index), x_inner=args.x_inner, x_outer=args.x_outer, y_min=args.y_min,
              y_max=args.y_max, pml=args.pml, fine=args.fine, coarse=args.coarse, factorization=args.factorization)
    comm = None
    if args.mpi:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    root = comm is None or comm.Get_rank() == 0
    workers = comm.Get_size() if comm is not None else args.processes
    if root:
        grid = make_grid(st)
        print(f"settings {json.dumps(st)}\ngrid {grid.shape} = {grid.size} points; "
              f"{len(block_edges(args.num_cells, workers)) - 1} blocks on {workers} "
              f"{'MPI ranks' if comm is not None else 'processes'} x {args.threads} thread(s), {args.factorization}",
              flush=True)
    runs, all_budgets = [], []
    for wl in args.wavelengths:
        t0 = time.time()
        if comm is not None:
            out = run_wavelength_mpi(st, wl, comm, args.threads)
            if not root:
                continue
            cells, ifaces, times = out
        else:
            cells, ifaces, times = run_wavelength(st, wl, args.processes, args.threads)
        res = budgets(cells, ifaces, wl)
        runs.append((cells, ifaces))
        all_budgets.append(res)
        p = res["project_forward"]
        print(f"wl {wl:.4f}: {time.time() - t0:.0f} s (blocks {min(times):.0f}-{max(times):.0f} s) | TE0 {p['te0']:.6f} "
              f"TM0 {p['tm0']:.3e} bound others {p['bound_others']:.2e} radiated {p['radiated']:.3e} | "
              f"TE0 radiation {res['te0_radiation']:.3e}", flush=True)
        # Saved after every wavelength, so a run cut short keeps what it finished.
        args.out.parent.mkdir(parents=True, exist_ok=True)
        eme.save_run(args.out, args.wavelengths[:len(runs)], runs, settings=st,
                     budgets=json.dumps(all_budgets, default=lambda v: [v.real, v.imag] if isinstance(v, complex)
                                        else v))
    if root:
        print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
