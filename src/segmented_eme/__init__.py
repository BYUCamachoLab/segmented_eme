"""segmented_eme: eigenmode expansion (EME) for bent, anisotropic waveguides, built on an open omega -> beta
finite-difference mode solver.

Modules:
- grid: rectilinear (graded) 2D Yee grid, with perfectly matched layers (PML) by complex coordinate stretching.
- geometry: cross-sections (polygons and materials), dispersive materials, and the exact transformation of a bend
  of curvature kappa into an equivalent straight guide (h = 1 - kappa x).
- smoothing: anisotropic subpixel averaging of eps and mu (Kottke et al., Phys. Rev. E 77, 036611, 2008) on each
  field component's own lattice.
- operators: finite-difference operators and the mode eigenproblem, beta x = M x for x = (Ex, Ey, Hx, Hy) with full
  eps and mu tensors (4N unknowns), or beta^2 Et = P Q Et when no tensor element couples z to x or y (2N).
- solver: ModeSolver (shift-invert Arnoldi with a sparse LU factorization: MKL PARDISO by default, SuperLU as the
  alternative) and ModeSet
  (the modes of one cross-section: overlaps, Gram, power and reciprocity matrices). Backward modes come from the left
  eigenvectors of the same factorization.
- eme: cells and interfaces, the projection interface (each wave is projected onto the biorthogonal modes of the cell
  it enters), its Lorentz-reciprocity form for media without mirror symmetry along the guide, its extension to
  gyrotropic media (separate backward modes and adjoint modes), the Redheffer cascade, power budgets, and saving and
  loading runs.
- dispersion: wavelength-dependent index models (polynomial fits of tables, Lorentzian, Sellmeier).

A typical bend run (see tfln_bend.run_bend and examples/):

    grid = ...                                   # Grid shared by every cell
    for each cell: eps, mu = sample_eps_mu(cross_section, grid, wavelength)
                   eps, mu = bend_transform(eps, grid, kappa), bend_transform(mu, grid, kappa)
                   modes = ModeSolver(grid, eps, mu).solve(wavelength, num_modes, n_guess, backward=True)
    interfaces = [eme.Interface.between(a, b) for neighbouring cells a, b]
    s = eme.cascade([eme.Cell.from_modes(m, length) ...], interfaces, wavelength)
"""
from . import eme
from .geometry import CrossSection, DispersiveMaterial, Material, bend_transform
from .grid import Axis, Grid, PMLSpec, graded_axis, uniform_axis
from .smoothing import sample_eps_mu
from .solver import ModeSet, ModeSolver, pardiso_available, sample_function, set_threads

__all__ = ["eme", "CrossSection", "DispersiveMaterial", "Material", "bend_transform", "Axis", "Grid", "PMLSpec",
           "graded_axis", "uniform_axis", "sample_eps_mu", "ModeSet", "ModeSolver", "pardiso_available",
           "sample_function", "set_threads"]
