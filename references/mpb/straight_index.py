"""Reference indices of the straight ridge from MPB (plane-wave eigensolver), at every heading in the x-cut crystal.

At heading theta the guide sees the LN tensor rotated into its own frame (tfln_bend.geometry.rotated_ln_tensor), with
an s-u off-diagonal element. MPB's cell is the guide's cross-section (u across, v up, both periodic, 8 x 5 um) with the
guide along the cell's no-size axis; find_k gives the wavevector of bands 1 (TE0) and 2 (TM0) at the given frequency.
The TE0 field decays ~3/um into the slab and ~5/um into the oxide, so the periodic images do not interact.

Parts (--parts):
1. 'models': how far the diagonal stand-ins (tfln_bend.geometry.diagonal_approximation) move the TE0 index from the
   full tensor, at 1.55 um and 64 px/um, every 15 degrees.
2. 'exact': the full-tensor indices at the headings of the FDTD grid-dispersion cells (references/meep) and every 15
   degrees, at 1.50, 1.55 and 1.60 um, for the constant-index model. MPB's index does not converge smoothly with
   resolution on this ridge: it scatters by ~1e-4 as the corners and the sloped sidewalls land differently on the
   grid, and the scatter shrinks with resolution. The reference index is therefore the mean over 112, 128 and 160
   px/um, with their half-range as its uncertainty (exact_indices).
3. 'dispersive': the same with dispersive materials ('table': the Sellmeier equations; 'fit': the Lorentzian band
   fit of the dispersive FDTD), 1.50-1.60 um in 25 nm steps.

    python straight_index.py --workers N --out RESULTS.jsonl [--parts models,exact,dispersive]
    python straight_index.py --analyse RESULTS.jsonl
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
from tfln_bend.materials import index_models

CELL_U = 8.0
CELL_V = 5.0

MODEL_ANGLES = [0, 15, 30, 45, 60, 75, 90]
MODELS = ["full", "arithmetic", "harmonic", "schur"]
# Directions (dx, dy) of the FDTD grid-dispersion cells (references/meep/bloch_cells.py), plus every 15 degrees.
GRID_ANGLES = [0.0, float(np.degrees(np.arctan2(1, 2))), 45.0, float(np.degrees(np.arctan2(2, 1))), 90.0]
EXACT_ANGLES = sorted(set(GRID_ANGLES) | {15.0, 30.0, 60.0, 75.0})
EXACT_WAVELENGTHS = [1.5, 1.55, 1.6]
EXACT_RESOLUTIONS = [112, 128, 160]
DISPERSIVE_WAVELENGTHS = [1.5, 1.525, 1.55, 1.575, 1.6]
DISPERSIVE_MATERIALS = ["table", "fit"]


def ln_medium(theta_deg, model, ln_index=LN_INDEX):
    """The LN medium in MPB's axes (x = u across the guide, y = v up, z = s along it)."""
    import meep as mp
    t = rotated_ln_tensor(np.radians(theta_deg), ln_index)   # (s, u, v)
    if model == "full":
        return mp.Medium(epsilon_diag=mp.Vector3(t[1, 1], t[2, 2], t[0, 0]),
                         epsilon_offdiag=mp.Vector3(t[1, 2], t[1, 0], t[2, 0]))   # (xy, xz, yz) = (uv, us, vs)
    d = diagonal_approximation(t, model)                       # (s, u, v)
    return mp.Medium(epsilon_diag=mp.Vector3(d[1], d[2], d[0]))


def indices(materials, wl):
    """(LN (n_x, n_y, n_z) in the chip frame, buried oxide, cladding) at wl: constants, or the dispersive models."""
    if materials == "constant":
        return LN_INDEX, OXIDE_INDEX, CLADDING_INDEX
    idx = index_models(materials, (1.5, 1.6))
    no, ne = float(idx["ln_o"](wl)), float(idx["ln_e"](wl))
    return (no, ne, no), float(idx["box"](wl)), float(idx["cvd"](wl))


def solve(case):
    """One MPB solve; case = (theta_deg, wavelength_um, resolution, model[, materials])."""
    theta, wl, res, model = case[:4]
    materials = case[4] if len(case) > 4 else "constant"
    import meep as mp
    from meep import mpb
    mp.verbosity(0)
    ln_index, oxide_index, cladding_index = indices(materials, wl)
    ln = ln_medium(theta, model, ln_index)
    half_base, half_top = BASE_WIDTH / 2, TOP_WIDTH / 2
    # The cell (v from -CELL_V/2 to CELL_V/2) is periodic, so every object must stay inside it: MPB wraps the parts
    # of an object that stick out of the cell round to the other side.
    box_height = CELL_V / 2 - SLAB_THICKNESS
    geometry = [
        mp.Block(center=mp.Vector3(0, -SLAB_THICKNESS - box_height / 2), size=mp.Vector3(mp.inf, box_height, mp.inf),
                 material=mp.Medium(index=oxide_index)),
        mp.Block(center=mp.Vector3(0, -SLAB_THICKNESS / 2), size=mp.Vector3(mp.inf, SLAB_THICKNESS, mp.inf),
                 material=ln),
        mp.Prism([mp.Vector3(-half_base, 0, -50), mp.Vector3(half_base, 0, -50),
                  mp.Vector3(half_top, ETCH_DEPTH, -50), mp.Vector3(-half_top, ETCH_DEPTH, -50)],
                 height=100, axis=mp.Vector3(0, 0, 1), material=ln),
    ]
    ms = mpb.ModeSolver(geometry_lattice=mp.Lattice(size=mp.Vector3(CELL_U, CELL_V, 0)),
                        geometry=geometry, default_material=mp.Medium(index=cladding_index),
                        resolution=res, num_bands=2, tolerance=1e-9)
    f = 1 / wl
    start = time.time()
    ks = ms.find_k(mp.NO_PARITY, f, 1, 2, mp.Vector3(0, 0, 1), 1e-9, 1.93 * f, 1.6 * f, 2.2 * f)
    # Fields of band 1 at its own k, for its polarization.
    ms.solve_kpoint(mp.Vector3(0, 0, ks[0]))
    e = np.asarray(ms.get_efield(1, bloch_phase=False))
    power = np.sum(np.abs(e) ** 2, axis=tuple(range(e.ndim - 1)))
    return dict(theta=theta, wl=wl, res=res, model=model, materials=materials,
                n1=ks[0] / f, n2=ks[1] / f,
                te_fraction=float(power[0] / power.sum()), seconds=time.time() - start)


def cases(parts):
    out = []
    if "models" in parts:
        out += [(float(t), 1.55, 64, m) for m in MODELS for t in MODEL_ANGLES]
    if "exact" in parts:
        out += [(t, wl, r, "full") for r in EXACT_RESOLUTIONS for wl in EXACT_WAVELENGTHS for t in EXACT_ANGLES]
    if "dispersive" in parts:
        out += [(t, wl, r, "full", m) for m in DISPERSIVE_MATERIALS for r in EXACT_RESOLUTIONS
                for wl in DISPERSIVE_WAVELENGTHS for t in EXACT_ANGLES]
    return list(dict.fromkeys(out))


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def exact_indices(rows, materials="constant"):
    """{(theta, wl): (n, spread, resolutions)}: the full-tensor index averaged over EXACT_RESOLUTIONS, and the
    half-range of those values, for one material model (rows without 'materials' are 'constant')."""
    series = {}
    for r in rows:
        if (r["model"] == "full" and r["res"] in EXACT_RESOLUTIONS
                and r.get("materials", "constant") == materials):
            series.setdefault((round(r["theta"], 3), r["wl"]), []).append(r)
    out = {}
    for key, rs in sorted(series.items()):
        n = np.array([r["n1"] for r in rs])
        out[key] = (float(n.mean()), float(np.ptp(n) / 2), sorted(r["res"] for r in rs))
    return out


def analyse(path):
    rows = load(path)
    print("1. Diagonal stand-ins against the full tensor (1.55 um, res 64): n_TE0, and model - full")
    print(f"{'theta':>6} {'full':>10} {'TE frac':>8} {'n_band2':>9} " + " ".join(f"{m:>11}" for m in MODELS[1:]))
    by = {(round(r["theta"], 3), r["model"]): r for r in rows if r["res"] == 64 and r["wl"] == 1.55}
    for t in MODEL_ANGLES:
        full = by.get((float(t), "full"))
        if full is None:
            continue
        diffs = " ".join(f"{by[(float(t), m)]['n1'] - full['n1']:+11.2e}" if (float(t), m) in by else f"{'':>11}"
                         for m in MODELS[1:])
        print(f"{t:6.1f} {full['n1']:10.6f} {full['te_fraction']:8.4f} {full['n2']:9.5f} {diffs}")
    ex = exact_indices(rows)
    if ex:
        print(f"\n2. Full tensor, mean over resolutions {EXACT_RESOLUTIONS} (+- half-range)")
        print(f"{'theta':>7} {'wl':>5} {'n':>10} {'+-':>8} {'resolutions':>14}")
        for (t, wl), (n, spread, res) in ex.items():
            print(f"{t:7.3f} {wl:5.2f} {n:10.6f} {spread:8.1e} {str(res):>14}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--parts", default="models,exact")
    parser.add_argument("--analyse", type=Path)
    args = parser.parse_args()
    if args.analyse:
        analyse(args.analyse)
        return
    todo = cases(args.parts.split(","))
    # Cheapest first, so problems show early.
    todo.sort(key=lambda c: c[2])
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
