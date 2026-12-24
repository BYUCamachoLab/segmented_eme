"""A coarse EME of the R = 30 um, 180 degree turn at one wavelength: cells, interfaces, cascade, power budget.

Uses 16 cells and a coarse grid so it finishes in a few minutes on 4 processes; the paper's runs use 120 and 240 cells
on 20 and 10 nm grids and extrapolate (python -m tfln_bend.run_bend --help).

    python examples/short_turn.py
"""
from segmented_eme import eme
from tfln_bend import run_bend

OUT = "short_turn.npz"
run_bend.main(["--radius", "30", "--turn", "--num-cells", "16", "--wavelengths", "1.55", "--fine", "0.04",
               "--coarse", "0.12", "--num-modes", "16", "--materials", "constant", "--processes", "4", "--out", OUT])

# Reload the saved cells and interfaces and compare interface treatments: the projection (default) stays bounded;
# plain mode matching inverts the interface matrices and can blow up when a mode has no partner across an interface.
# (With the full x-cut tensor the cells lack mirror symmetry, and only the projection's reciprocity form applies.)
cells, interfaces, wavelength, settings = eme.load_run(OUT)
s = eme.cascade(cells, interfaces, wavelength, method="project", reflections=False)
budget = eme.budget(cells, s)
print(f"TE0 -> TE0 {budget['te0']:.4f}, TE0 -> TM0 {budget['tm0']:.4f}, other bound modes {budget['bound_others']:.2e}, "
      f"radiated {budget['radiated']:.4f}")
