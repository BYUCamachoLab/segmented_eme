"""Modes of the x-cut TFLN ridge at one heading, straight and bent: the building block of every EME cell.

Runs in about a minute on a laptop with the coarse grid below (fine = 0.04 um); the paper's runs use 0.02 and 0.01 um.

    python examples/ridge_modes.py
"""
import numpy as np

from segmented_eme import ModeSolver, bend_transform, sample_eps_mu
from tfln_bend import cells

WAVELENGTH = 1.55       # um
HEADING = np.radians(45)  # guide direction relative to the crystal's x axis
RADIUS = 100.0          # um

grid = cells.ridge_grid(fine=0.04, coarse=0.12, x_range=(-8.0, 3.0), y_range=(-2.3, 2.6), pml=1.0)
ln, oxide, cladding = cells.materials("constant", HEADING, ln_model="full")
eps, mu = sample_eps_mu(cells.ridge_cross_section(ln, oxide, cladding), grid, wavelength=WAVELENGTH)

for curvature in (0.0, 1 / RADIUS):
    solver = ModeSolver(grid, bend_transform(eps, grid, curvature), bend_transform(mu, grid, curvature))
    modes = solver.solve(WAVELENGTH, num_modes=6, n_guess=1.95)
    te = modes.te_fraction()
    pml = modes.pml_fraction()
    label = "straight" if curvature == 0 else f"bent, R = {RADIUS:g} um"
    print(f"{label}: grid {grid.shape}")
    # Besides the guided TE0 and TM0, the solver returns modes that carry most of their power in the PML; in the bend,
    # where the equivalent index rises outward, some of them have a higher Re n_eff than TE0. eme.identify uses the
    # same 5 % cut to tell them apart.
    for n, t, p in zip(modes.neff, te, pml):
        kind = "TE-like" if t >= 0.5 else "TM-like"
        where = "guided" if p < 0.05 else "PML mode"
        print(f"  n_eff = {n.real:.6f} {n.imag:+.1e}j   {kind} ({t:.2f})   power in PML {p:.1e}   {where}")
