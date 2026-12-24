"""The curvature shift of the TE0 index from MPB: an independent check of the EME's bent cells.

A guide bent at radius R is a straight guide with transformed media (u radial outward from the centreline, s = R phi
along it, h = 1 + u / R):

    eps'_uu = h eps_uu, eps'_ss = eps_ss / h, eps'_vv = h eps_vv, eps'_us = eps_us, eps'_sv = eps_sv,
    eps'_uv = h eps_uv, and the same for mu,

whose TE0 wavevector along s gives the index referred to the centreline. The straight guide (R = inf) is solved with
the same material function and grid, so the difference n(R) - n(inf), the curvature shift, carries little
discretization error. The bend turns left, so the centre of curvature is on the guide's left (u_left = -u_radial).

    python bent_index.py --workers N --out RESULTS.jsonl
    python bent_index.py --analyse RESULTS.jsonl
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tfln_bend.cells import (BASE_WIDTH, CLADDING_INDEX, ETCH_DEPTH, LN_INDEX, OXIDE_INDEX, SLAB_THICKNESS,
                             TOP_WIDTH)
from tfln_bend.geometry import diagonal_approximation, rotated_ln_tensor

CELL_U = 8.0
CELL_V = 5.0
ANGLES = [0.0, 45.0, 90.0]
MODELS = ["full", "arithmetic"]
RADII = [np.inf, 100.0]
RESOLUTIONS = [64, 96, 128]


def guide_frame_tensor(theta_deg, model):
    """LN tensor in MPB's axes (x = u radial outward, y = v up, z = s along the guide)."""
    t = rotated_ln_tensor(np.radians(theta_deg), LN_INDEX)           # (s, u_left, v)
    if model != "full":
        t = np.diag(diagonal_approximation(t, model))
    # (s, u_left, v) -> (x = -u_left, y = v, z = s)
    p = np.array([[0, -1, 0], [0, 0, 1], [1, 0, 0]], dtype=float)
    return p @ t @ p.T


def conformal(eps, radius, x):
    """Exact conformal media at radial coordinate x (outward from the centreline), as 3x3 eps and mu."""
    h = 1.0 + x / radius if np.isfinite(radius) else 1.0
    scale = np.array([[h, h, 1.0], [h, h, 1.0], [1.0, 1.0, 1.0 / h]])   # (u, v, s) = (x, y, z)
    return eps * scale, np.diag([h, h, 1.0 / h])


def solve(case):
    theta, wl, res, model, radius = case
    import meep as mp
    from meep import mpb
    mp.verbosity(0)
    ln = guide_frame_tensor(theta, model)
    oxide = np.eye(3) * OXIDE_INDEX ** 2
    cladding = np.eye(3) * CLADDING_INDEX ** 2
    half_base, half_top = BASE_WIDTH / 2, TOP_WIDTH / 2

    def material(p):
        x, y = p.x, p.y
        if y < -SLAB_THICKNESS:
            eps = oxide
        elif y < 0:
            eps = ln
        elif y <= ETCH_DEPTH and abs(x) <= half_base - (half_base - half_top) * y / ETCH_DEPTH:
            eps = ln
        else:
            eps = cladding
        e, m = conformal(eps, radius, x)
        return mp.Medium(epsilon_diag=mp.Vector3(e[0, 0], e[1, 1], e[2, 2]),
                         epsilon_offdiag=mp.Vector3(e[0, 1], e[0, 2], e[1, 2]),
                         mu_diag=mp.Vector3(m[0, 0], m[1, 1], m[2, 2]))

    ms = mpb.ModeSolver(geometry_lattice=mp.Lattice(size=mp.Vector3(CELL_U, CELL_V, 0)), default_material=material,
                        resolution=res, num_bands=2, tolerance=1e-9)
    f = 1 / wl
    start = time.time()
    ks = ms.find_k(mp.NO_PARITY, f, 1, 2, mp.Vector3(0, 0, 1), 1e-9, 1.95 * f, 1.6 * f, 2.2 * f)
    return dict(theta=theta, wl=wl, res=res, model=model, radius=None if not np.isfinite(radius) else radius,
                n1=ks[0] / f, n2=ks[1] / f, seconds=time.time() - start)


def analyse(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    table = {}
    for r in rows:
        table[(r["theta"], r["model"], r["res"], r["radius"])] = r["n1"]
    resolutions = sorted({r["res"] for r in rows})
    print("Curvature shift of the TE0 index, n(R = 100 um) - n(straight), same material function and grid:")
    print(f"{'theta':>6} {'model':>11} " + " ".join(f"{'res ' + str(r):>11}" for r in resolutions) +
          f" {'straight n (res ' + str(resolutions[-1]) + ')':>24}")
    for t in ANGLES:
        for m in MODELS:
            shifts = [table.get((t, m, r, 100.0), np.nan) - table.get((t, m, r, None), np.nan) for r in resolutions]
            print(f"{t:6.1f} {m:>11} " + " ".join(f"{s:+11.3e}" for s in shifts) +
                  f" {table.get((t, m, resolutions[-1], None), np.nan):24.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--analyse", type=Path)
    parser.add_argument("--resolutions", type=int, nargs="+", default=RESOLUTIONS)
    args = parser.parse_args()
    if args.analyse:
        analyse(args.analyse)
        return
    todo = [(t, 1.55, r, m, R) for r in args.resolutions for t in ANGLES for m in MODELS for R in RADII]
    print(f"{len(todo)} MPB solves on {args.workers} workers", flush=True)
    import multiprocessing as mpc
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mpc.get_context("spawn")) as pool:
        for result in pool.map(solve, todo):
            print("RESULT " + json.dumps(result), flush=True)
            if args.out:
                with open(args.out, "a") as f:
                    f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
