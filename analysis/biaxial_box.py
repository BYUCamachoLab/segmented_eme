"""Why the biaxial film's second mode has no MPB reference in the bent guide: it leaks into the slab, and in a periodic
cell without absorbing layers, like MPB's, its curvature shift at R = 100 um depends on the cell's width. seg_eme with
MPB's boundary conditions, at cell widths of 8 (MPB's), 9, 10 and 12 um (about a minute on 12 cores):

    python -m analysis.biaxial_box --workers 12        ->  data/biaxial_box.json
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from segmented_eme import Grid, ModeSolver, uniform_axis
from segmented_eme.geometry import bend_transform
from segmented_eme.smoothing import sample_eps_mu
from tfln_bend import biaxial, cells as tc

from .common import DATA

HEADINGS, WIDTHS, RADIUS, STEP = (0.0, 60.0, 120.0), (8.0, 9.0, 10.0, 12.0), 100.0, 1 / 32


def solve(case):
    heading, width, radius = case
    grid = Grid(uniform_axis(-width / 2, width / 2, STEP, periodic=True), uniform_axis(-2.3, 2.7, STEP, periodic=True))
    film, oxide, clad = tc.materials("constant", np.radians(heading), "full", biaxial.chip_tensor(1.55).tolist())
    eps, mu = sample_eps_mu(tc.ridge_cross_section(film, oxide=oxide, cladding=clad), grid, wavelength=1.55)
    if radius:
        eps, mu = bend_transform(eps, grid, 1 / radius), bend_transform(mu, grid, 1 / radius)
    neff = ModeSolver(grid, eps, mu).solve(1.55, 12, 1.95).neff.real
    return case, np.sort(neff)[::-1][:2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    cases = [(h, w, r) for h in HEADINGS for w in WIDTHS for r in (None, RADIUS)]
    with ProcessPoolExecutor(args.workers) as pool:
        n = dict(pool.map(solve, cases))
    rows = []
    for h in HEADINGS:
        for w in WIDTHS:
            shift = n[(h, w, RADIUS)] - n[(h, w, None)]
            rows.append(dict(heading=h, width=w, shift_mode1=float(shift[0]), shift_mode2=float(shift[1])))
            print(f"{h:5.0f} deg, {w:4.0f} um: mode 1 {shift[0]:+.3e}, mode 2 {shift[1]:+.3e}")
    (DATA / "biaxial_box.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
