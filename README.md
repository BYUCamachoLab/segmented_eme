# segmented_eme

Eigenmode expansion (EME) for bent, anisotropic optical waveguides, built on an open finite-difference mode solver,
and the code and scripts behind the paper *Reciprocity-consistent eigenmode expansion for bent anisotropic waveguides*
(B. Szamosfalvi and R. M. Camacho, in preparation).

The method cuts a long, slowly varying waveguide, such as a racetrack bend, into cells of constant cross-section.
It takes any symmetric permittivity tensor, evaluated at each wavelength, so the film can be uniaxial or biaxial, cut
in any orientation, and dispersive. The paper's main example is x-cut thin-film lithium niobate. Gyrotropic
(magneto-optical) media, whose tensors are not symmetric, work too: pass the tensor as it is, and
`solve(backward=True)` finds the backward modes in a second solve (about twice the time per cell). This extension is
checked against exact solutions of small problems (`analysis/gyrotropic.py`), not against FDTD.

1. **Modes.** A frequency-domain mode solver computes each cell's modes. It uses a 2D Yee grid with perfectly matched
   layers, the full permittivity tensor, the exact transformation of a bend into an equivalent straight guide, and
   anisotropic subpixel smoothing. Its operators are exactly symmetric under the discrete unconjugated overlap, so the
   computed modes are biorthogonal to within 3e-9 in the paper's cells (3e-12 to 3e-9, over all 30 modes including
   those in the PML; `analysis/biorthogonality.py`). The backward modes come from the left eigenvectors of
   the same factorization. The sparse factorization is Intel MKL's PARDISO (through pydiso) by default, with SciPy's
   SuperLU as the alternative (`factorization="superlu"`); the two give the same S-parameters to ~1e-8 or better
   (`analysis/backend_check.py`).
2. **Interfaces.** Each interface projects the incident wave onto the modes of the cell it enters. In media without
   mirror symmetry along the guide (such as x-cut lithium niobate at a general heading), the projection is written in
   the Lorentz-reciprocity form that pairs each forward mode with its own backward partner.
3. **Cascade.** A Redheffer cascade gives the S-matrix.

## Layout

```
src/segmented_eme/      the solver (installable package)
    grid.py             graded 2D Yee grid, PML by complex coordinate stretching
    geometry.py         cross-sections, materials, the bend transformation
    smoothing.py        anisotropic subpixel smoothing of eps and mu
    operators.py        finite-difference operators, the 2N / 4N eigenproblems
    solver.py           ModeSolver (shift-invert Arnoldi), ModeSet (overlaps, backward modes)
    eme.py              cells, interfaces (projection, reciprocity form), cascade, budgets, save/load
    dispersion.py       index models: table fits, Lorentzian, Sellmeier
src/tfln_bend/          the paper's device: x-cut TFLN ridge and racetrack bend
    materials.py        LN (Zelmon et al. 1997) and fused silica (Malitson 1965); Lorentzian band fits
    geometry.py         clothoid-arc bend, its EME cells, the film's tensor in the guide's frame
    biaxial.py          the biaxial test film: KNbO3 in a tilted orientation, all six tensor elements nonzero
    cells.py            the ridge cross-section and grid
    run_bend.py         one EME run: python -m tfln_bend.run_bend --help
references/mpb/         MPB reference indices (straight ridge at every heading; curvature shift; the biaxial film)
references/meep/        3D FDTD references (Meep): the R = 30 um turn, the R = 100 um bend, and the Bloch cells
                        that measure the FDTD's grid dispersion; fdtd/ holds the S-parameter code they use
slurm/                  job scripts; submit_paper_runs.sh lists every EME run behind the paper
analysis/               from runs/ to the paper's numbers (python -m analysis.<name>): bend100, turn30,
                        fdtd_resolution, biaxial_turn, source_modes, interfaces, passivity, mode_count, turn_contributions,
                        biorthogonality, mpb_validation, biaxial, gyrotropic, cell_modes, cost, backend_check;
                        reference_phase.py holds the FDTD grid correction
data/                   the reduced results the analysis writes (the figures read these)
figures/                the paper's figures from data/ (python -m figures.<name>), written to figures/out/
examples/               ridge_modes.py, short_turn.py
tests/                  python -m pytest
runs/                   raw results (not in the repository; see below)
```

## Installation

```
mamba env create -f environment.yml && mamba activate segmented-eme     # everything below, from conda-forge
# or
pip install -e .                    # numpy, scipy, shapely, pydiso (MKL PARDISO, x86-64 only)
pip install -e ".[test,mpi,analysis]"    # plus pytest, mpi4py (multi-node runs), matplotlib (figures)
```

PARDISO needs MKL, which is x86-64 only; elsewhere (e.g. ARM) the solver falls back to SuperLU with a warning, about
1.5 times slower per cell on one thread and with ~3 times the memory. `ModeSolver.solve(..., factorization="superlu")`
or `run_bend --factorization superlu` asks for SuperLU explicitly; the paper's production runs used SuperLU, and
reruns with PARDISO agree to ~1e-12 at the 20 nm mesh and ~1e-8 at 10 nm (TE0 power, S21 phase; TM0 to 3e-7
relative), far inside the paper's tolerances (`analysis/backend_check.py`, `data/backend_check.json`).

The references need [Meep and MPB](https://meep.readthedocs.io) (`conda install -c conda-forge pymeep`, or `pymeep` from
PyPI), and the FDTD scripts also need gdsfactory, trimesh and mapbox_earcut.

## Quick start

```
python examples/ridge_modes.py      # TE0/TM0 of the ridge at 45 degrees, straight and at R = 100 um
python examples/short_turn.py       # a coarse 16-cell EME of the R = 30 um turn
python -m pytest                    # solver and device tests
```

A minimal use of the solver on your own cross-section:

```python
from shapely.geometry import box
from segmented_eme import CrossSection, Grid, Material, ModeSolver, sample_eps_mu, uniform_axis

xs = CrossSection(Material.isotropic(1.444)).add(box(-0.6, 0.0, 0.6, 0.3), Material.isotropic(2.2))
grid = Grid(uniform_axis(-3, 3, 0.02, pml=1.0), uniform_axis(-2, 2.3, 0.02, pml=1.0))
eps, mu = sample_eps_mu(xs, grid)
modes = ModeSolver(grid, eps, mu).solve(1.55, num_modes=4, n_guess=1.9)
print(modes.neff)
```

## Reproducing the paper

Every step writes into `runs/`, which the analysis reads by file name.

1. EME runs: `bash slurm/submit_paper_runs.sh` (Slurm job arrays; about 300 node-hours in all). Output:
   `runs/seg_eme/<family>_c<cells>_f<mesh>_w<first wavelength>.npz`, each family split over several array tasks.
   By default each task runs over MPI (`slurm/run_bend_mpi.sbatch`, up to 2 nodes) with MKL PARDISO: 15 ranks x 8
   threads per node at 20 nm, 60 x 1 at 10 nm; `--pool` runs a pool of processes on one node instead
   (`slurm/run_bend.sbatch`), and `--superlu` uses SuperLU, as the paper's production runs did.
   Every cell is solved once, and the output does not depend on how the cells are split: reruns of production files
   with 8 processes, 8 ranks on two nodes, and one rank per cell were bitwise identical.
2. References (`slurm/run_mpb.sbatch` and `slurm/run_meep.sbatch` show the sizes used):
   - MPB: `references/mpb/straight_index.py --parts models,exact,dispersive --out runs/mpb/straight_index.jsonl`
     and `references/mpb/bent_index.py --resolutions 32 48 64 --out runs/mpb/bent_index.jsonl`; for the biaxial film
     `references/mpb/biaxial_index.py --out runs/mpb/biaxial_index.jsonl`.
   - FDTD (Meep):
     - `references/meep/turn.py` at 20, 30 and 40 px/um, for the x-cut crystal, the control crystal, the dispersive
       media and the biaxial film (`--biaxial`): `runs/meep/turn_R30[_control|_dispersive|_biaxial]_res<r>.npz`;
       more 20 px/um runs with the source centred at 1.45 and 1.60 um (biaxial) and 1.60 um (x-cut), see the docstring;
     - `references/meep/source_modes.py`: the other guided modes that the source launches away from its centre wavelength,
       at 20, 30 and 40 px/um: `runs/meep/source_modes_<film>_centre<wl>_res<r>.npz`;
     - `references/meep/bend.py` at 30 px/um, constant and dispersive, and at 20 and 10 px/um, constant:
       `runs/meep/bend_R100[_dispersive]_res<r>.npz`;
     - `references/meep/bloch_cells.py` at headings 0, 26.6, 45, 63.4 and 90 degrees:
       `runs/meep/bloch_cells[_dispersive].jsonl`.
   - The dispersive FDTD runs used Meep with subpixel averaging of the Lorentzian susceptibilities (Meep pull request
     #3293). In our tests with stock Meep, which point-samples them, the dispersive turn converged erratically with
     resolution.
3. Analysis, from the repository root:
   - `python -m analysis.bend100 --materials constant` (also `table` and `fit`): the R = 100 um bend, extrapolated
     in cells and mesh, against Meep with its grid dispersion removed (`analysis/reference_phase.py`) and against a
     semi-analytic model built from MPB. Writes `data/bend100_<materials>.npz`.
   - `python -m analysis.turn30`: the R = 30 um turn against Meep, by crystal. The TM0 fringe moves in wavelength
     with Meep's resolution and seg_eme's mesh, so those two extrapolations are peak-aligned
     (`analysis.common.aligned_limit`). Writes `data/turn30.npz`.
   - `python -m analysis.fdtd_resolution`: the FDTD runs at several resolutions. The transmitted and converted power of the
     bend at 10-30 px/um and its extrapolation, and the TE0 phases of the bend and the turn extrapolated to zero grid
     step, a check that uses neither MPB nor the grid correction. Writes `data/fdtd_resolution.npz`.
   - `python -m analysis.biaxial_turn`: the turn in the biaxial film (`bash slurm/submit_paper_runs.sh biaxial`) against
     Meep, mode by mode, with the FDTD powers corrected for the centre wavelength of the source. Writes
     `data/biaxial_turn.npz`.
   - `python -m analysis.source_modes`: how the source changes the conversion peak of the x-cut turn, and the uncertainty
     of the biaxial correction. Writes `data/source_modes.npz`.
   - `python -m analysis.interfaces`: the projection against plain mode matching and the polar correction, re-cascading
     the saved runs at 30-480 cells (`bash slurm/submit_paper_runs.sh cell_sweep` adds 30, 60 and 480). Writes
     `data/interfaces.npz`. Passivity is judged by the largest power gain of the cascade, measured with the
     ports' power matrices; the modes reaching into the PML make those non-diagonal.
   - `python -m analysis.passivity --workers 16`: the largest power gain of the projection cascade for every stored run and
     wavelength, without new mode solves (under a minute on 16 cores). Writes `data/passivity.json`.
   - `python -m analysis.turn_contributions`: the TM0 amplitudes generated in the turn's two ramps and its arc, which show why
     the conversion peaks in wavelength. Writes `data/turn_contributions.json`.
   - `python -m analysis.mode_count`: 45 and 60 modes per cell against the 30 of every other run
     (`bash slurm/submit_paper_runs.sh mode_count`). Writes `data/mode_count.json`.
   - `python -m analysis.biorthogonality`: solves a few cells of each bend and measures the modes' biorthogonality.
     Writes `data/biorthogonality.npz`.
   - `python -m analysis.mpb_validation`: seg_eme's straight and bent cross-sections against MPB. Its 80 mode solves
     run first: `sbatch slurm/run_solves.sbatch analysis.mpb_validation --solve` (~30 min on 16 cores), into
     `runs/seg_eme/cross_sections.jsonl`. Writes `data/mpb_validation.npz`.
   - `python -m analysis.biaxial`: the biaxial film's cross-sections against MPB, its biorthogonality, and the power
     gain of its R = 100 um bend. Needs `sbatch slurm/run_solves.sbatch analysis.biaxial --solve` and
     `tfln_bend.run_bend --biaxial --materials constant --radius 100 --fine 0.02 --coarse 0.1 --wavelengths 1.55`
     at 60, 120 and 240 cells (`--out runs/seg_eme/bend100_biaxial_full_c<cells>_f0.02_w1.55.npz`). Writes
     `data/biaxial.npz`.
   - `python -m analysis.biaxial_box --workers 12`: why the bent biaxial guide's second mode, which leaks into the slab,
     is not compared with MPB. Writes `data/biaxial_box.json`.
   - `python -m analysis.gyrotropic --workers 32`: the extension to gyrotropic films, against exact solutions and an exact
     cascade with all modes of a small grid (~50 min on 32 cores; `--parts` runs `modes`, `exact` or `passive` alone).
     Writes `data/gyrotropic.json`.
   - `python -m analysis.cell_modes`: the modes of one bent cell, forward and backward (a few minutes). Writes
     `data/cell_modes.npz`.
   - `python -m analysis.cost`: run times and memory from the logs and Slurm accounting. Writes `data/cost.json`.
     The PARDISO rows come from `bash slurm/submit_cost_benchmark.sh` (one wavelength of each family, after the
     production runs).
   - `python -m analysis.backend_check`: those PARDISO reruns against the SuperLU production runs. Writes
     `data/backend_check.json`.
4. Figures, each from `data/` (run from the repository root with `PYTHONPATH=src` unless the package is
   installed): `python -m figures.overview` (Fig. 1), `figures.cell_modes` (2), `figures.interfaces` (3),
   `figures.grid_correction` (4), `figures.mpb_validation` (5), `figures.biaxial` (6), `figures.turn` (7),
   `figures.convergence` (8) and `figures.bend100` (9; constant indices and the Lorentzian fits as two rows, or one row
   with `--materials constant|table|fit`).

## Material data

- Congruent LN: D. E. Zelmon, D. L. Small and D. Jundt, J. Opt. Soc. Am. B **14**, 3319 (1997).
- Fused silica: I. H. Malitson, J. Opt. Soc. Am. **55**, 1205 (1965).
- KNbO3 (the biaxial test film): B. Zysset, I. Biaggio and P. Günter, J. Opt. Soc. Am. B **9**, 380 (1992).

## License

MIT (see LICENSE).
