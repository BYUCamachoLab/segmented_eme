"""MPB reference for a film whose tensor has all six elements (tfln_bend.biaxial): the two highest-index modes of the
ridge at 1.55 um.

- 'straight': headings every 30 degrees over 0-150 (the tilted crystal has no mirror symmetry with the chip, so the
  range is 180 degrees), at 112, 128 and 160 px/um; the mean is the reference and the half-range its spread, as in
  straight_index.py.
- 'bent': the transformed medium at R = 100 um and the straight guide with the same material function and grid, at 48
  and 64 px/um, as in bent_index.py.

    python biaxial_index.py --workers N --out RESULTS.jsonl
"""
import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import bent_index as bent
from tfln_bend import biaxial
from tfln_bend.cells import BASE_WIDTH, CLADDING_INDEX, ETCH_DEPTH, OXIDE_INDEX, SLAB_THICKNESS, TOP_WIDTH
from tfln_bend.geometry import rotated_ln_tensor

WL = 1.55
HEADINGS = (0.0, 30.0, 60.0, 90.0, 120.0, 150.0)
BENT_HEADINGS = (0.0, 60.0, 120.0)
RADIUS = 100.0
STRAIGHT_RES, BENT_RES = (112, 128, 160), (48, 64)
CELL_U, CELL_V = bent.CELL_U, bent.CELL_V
P = np.array([[0, -1, 0], [0, 0, 1], [1, 0, 0]], dtype=float)     # (s, u_left, v) -> (x = -u_left, y = v, z = s)


def medium(e, m=None):
    import meep as mp
    kw = {} if m is None else dict(mu_diag=mp.Vector3(m[0, 0], m[1, 1], m[2, 2]))
    return mp.Medium(epsilon_diag=mp.Vector3(e[0, 0], e[1, 1], e[2, 2]),
                     epsilon_offdiag=mp.Vector3(e[0, 1], e[0, 2], e[1, 2]), **kw)


def solve(case):
    kind, theta, res, radius = case
    import meep as mp
    from meep import mpb
    mp.verbosity(0)
    film = P @ rotated_ln_tensor(np.radians(theta), biaxial.chip_tensor(WL)) @ P.T
    half_base, half_top = BASE_WIDTH / 2, TOP_WIDTH / 2
    lattice = mp.Lattice(size=mp.Vector3(CELL_U, CELL_V, 0))
    if kind == "straight":
        height = CELL_V / 2 - SLAB_THICKNESS
        geometry = [
            mp.Block(center=mp.Vector3(0, -SLAB_THICKNESS - height / 2), size=mp.Vector3(mp.inf, height, mp.inf),
                     material=mp.Medium(index=OXIDE_INDEX)),
            mp.Block(center=mp.Vector3(0, -SLAB_THICKNESS / 2), size=mp.Vector3(mp.inf, SLAB_THICKNESS, mp.inf),
                     material=medium(film)),
            mp.Prism([mp.Vector3(-half_base, 0, -50), mp.Vector3(half_base, 0, -50),
                      mp.Vector3(half_top, ETCH_DEPTH, -50), mp.Vector3(-half_top, ETCH_DEPTH, -50)],
                     height=100, axis=mp.Vector3(0, 0, 1), material=medium(film))]
        kw = dict(geometry=geometry, default_material=mp.Medium(index=CLADDING_INDEX))
    else:
        oxide, cladding = np.eye(3) * OXIDE_INDEX ** 2, np.eye(3) * CLADDING_INDEX ** 2

        def material(p):
            if p.y < -SLAB_THICKNESS:
                eps = oxide
            elif p.y < 0 or (p.y <= ETCH_DEPTH
                             and abs(p.x) <= half_base - (half_base - half_top) * p.y / ETCH_DEPTH):
                eps = film
            else:
                eps = cladding
            return medium(*bent.conformal(eps, radius, p.x))
        kw = dict(default_material=material)
    ms = mpb.ModeSolver(geometry_lattice=lattice, resolution=res, num_bands=2, tolerance=1e-9, **kw)
    f, start = 1 / WL, time.time()
    ks = ms.find_k(mp.NO_PARITY, f, 1, 2, mp.Vector3(0, 0, 1), 1e-9, 1.95 * f, 1.6 * f, 2.3 * f)
    return dict(kind=kind, theta=theta, res=res, radius=None if not np.isfinite(radius) else radius,
                n1=ks[0] / f, n2=ks[1] / f, seconds=time.time() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    todo = [("straight", h, r, np.inf) for r in STRAIGHT_RES[::-1] for h in HEADINGS]
    todo += [("bent", h, r, radius) for r in BENT_RES[::-1] for h in BENT_HEADINGS for radius in (np.inf, RADIUS)]
    print(f"{len(todo)} MPB solves on {args.workers} workers", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool, \
            open(args.out, "w") as f:
        for row in pool.map(solve, todo):
            print("RESULT " + json.dumps(row), flush=True)
            f.write(json.dumps(row) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
