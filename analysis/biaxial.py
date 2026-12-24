"""A film whose permittivity tensor has all six elements (tfln_bend.biaxial: KNbO3, biaxial, in an arbitrary fixed
orientation) in the paper's ridge geometry at 1.55 um: does the method hold beyond x-cut LN's single off-diagonal
element?

- the two highest-index guided modes of the straight ridge at six headings, and their curvature shift at R = 100 um at
  three, against MPB (references/mpb/biaxial_index.py), with seg_eme at 20 and 10 nm extrapolated as in
  mpb_validation.py; the diagonal model (all off-diagonal elements dropped) shows what the off-diagonal part does;
- forward-backward biorthogonality of 30 modes in three cells of the R = 100 um bend;
- the R = 100 um bend's cascade at 60, 120 and 240 cells (tfln_bend.run_bend --biaxial): its largest power gain, and
  where the fundamental mode's power goes. There is no FDTD reference for this film.

    python -m analysis.biaxial --solve --workers 12    ->  runs/seg_eme/biaxial.jsonl
    python -m analysis.biaxial                         ->  data/biaxial.npz
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .common import DATA, RUNS, load_jsonl, mesh_limit

HEADINGS = (0.0, 30.0, 60.0, 90.0, 120.0, 150.0)
BENT_HEADINGS = (0.0, 60.0, 120.0)
WL, RADIUS, FINES = 1.55, 100.0, (0.02, 0.01)
CELLS = (60, 120, 240)
CHECK_CELLS = (0, 15, 60)                 # of 120: straight end, inside the ramp, the arc
NUM_MODES, N_GUESS = 6, 1.95              # as for LN, whose indices are close
OUT = RUNS / "seg_eme" / "biaxial.jsonl"


def settings(fine):
    from tfln_bend import biaxial
    return dict(fine=fine, coarse=5 * fine, x_inner=3.0, x_outer=8.0, y_min=-2.3, y_max=2.6, pml=1.0,
                materials="constant", ln_model="full", ln_index=biaxial.chip_tensor(WL).tolist(), fit_band=[1.5, 1.6],
                num_modes=30, n_guess=N_GUESS, radius=RADIUS, num_cells=120, turn=False)


def cases():
    out = [("index", h, f, "full", None) for h in HEADINGS for f in FINES]
    out += [("index", h, f, "full", RADIUS) for h in BENT_HEADINGS for f in FINES]
    out += [("index", h, f, "arithmetic", None) for h in HEADINGS for f in FINES]
    out += [("cell", k, 0.02, "full", None) for k in CHECK_CELLS]
    return sorted(out, key=lambda c: (c[2], c[3] != "full"))      # the longest solves first


def solve(case):
    from segmented_eme import ModeSolver
    from segmented_eme.geometry import bend_transform
    from segmented_eme.smoothing import sample_eps_mu
    from tfln_bend import cells as tc
    from tfln_bend.geometry import bend_cells
    from tfln_bend.run_bend import make_grid, solve_cell
    kind, where, fine, model, radius = case
    t0, st = time.time(), settings(fine)
    grid = make_grid(st)
    if kind == "cell":
        modes = solve_cell(st, grid, bend_cells(RADIUS, 120)[where], WL)
        eye = np.eye(modes.neff.size)
        return dict(kind=kind, cell=where, pair=float(np.abs(modes.reciprocity(modes.backward) / -2 - eye).max()),
                    forward=float(np.abs(modes.reciprocity(modes)).max() / 2),
                    guided=int(np.sum(modes.pml_fraction() < 0.05)), seconds=time.time() - t0)
    film, oxide, clad = tc.materials("constant", np.radians(where), model, st["ln_index"])
    eps, mu = sample_eps_mu(tc.ridge_cross_section(film, oxide=oxide, cladding=clad), grid, wavelength=WL)
    if radius:
        eps, mu = bend_transform(eps, grid, 1 / radius), bend_transform(mu, grid, 1 / radius)
    modes = ModeSolver(grid, eps, mu).solve(WL, NUM_MODES, N_GUESS)
    top = [i for i in np.argsort(-modes.neff.real) if modes.pml_fraction()[i] < 0.05][:2]
    return dict(kind=kind, heading=where, fine=fine, model=model, radius=radius, formulation=modes.formulation,
                n=[float(modes.neff[i].real) for i in top], loss=[float(modes.neff[i].imag) for i in top],
                te=[float(modes.te_fraction()[i]) for i in top], seconds=time.time() - t0)


def run_solves(workers):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    todo = cases()
    print(f"{len(todo)} solves on {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool, open(OUT, "w") as f:
        for row in pool.map(solve, todo):
            print("RESULT " + json.dumps(row), flush=True)
            f.write(json.dumps(row) + "\n")
            f.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solve", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    if args.solve:
        run_solves(args.workers)
        return
    from segmented_eme import eme
    from .interfaces import find_run, overlap, power_gain
    rows = load_jsonl("seg_eme/biaxial.jsonl")
    by = {(r["heading"], r["fine"], r["model"], r["radius"]): r for r in rows if r["kind"] == "index"}

    def seg(h, model="full", radius=None):
        return mesh_limit(*(np.array(by[(h, f, model, radius)]["n"]) for f in FINES))

    mpb = load_jsonl("mpb/biaxial_index.jsonl")
    ref = {h: np.array([(r["n1"], r["n2"]) for r in mpb if r["kind"] == "straight" and r["theta"] == h])
           for h in HEADINGS}
    data = dict(headings=np.array(HEADINGS), bent_headings=np.array(BENT_HEADINGS))
    data["seg"] = np.array([seg(h) for h in HEADINGS])
    data["mpb"] = np.array([ref[h].mean(0) for h in HEADINGS])
    data["mpb_spread"] = np.array([np.ptp(ref[h], axis=0) / 2 for h in HEADINGS])
    data["te"] = np.array([by[(h, FINES[1], "full", None)]["te"] for h in HEADINGS])
    data["diag"] = np.array([seg(h, "arithmetic") for h in HEADINGS])
    print("Straight ridge, all six elements: seg_eme (-> 0 mesh) minus MPB (+- half-range); diagonal minus full")
    for i, h in enumerate(HEADINGS):
        d, g = data["seg"][i] - data["mpb"][i], data["diag"][i] - data["seg"][i]
        print(f"  {h:5.0f} deg  n {data['seg'][i].round(6)}  TE {data['te'][i].round(3)}  diff {d[0]:+.2e} {d[1]:+.2e}"
              f"  (+- {data['mpb_spread'][i][0]:.1e} {data['mpb_spread'][i][1]:.1e})  diagonal {g[0]:+.2e} {g[1]:+.2e}")
    bent = {(r["theta"], r["res"], r["radius"]): np.array([r["n1"], r["n2"]]) for r in mpb if r["kind"] == "bent"}
    data["curv_seg"] = np.array([seg(h, radius=RADIUS) - seg(h) for h in BENT_HEADINGS])
    data["curv_mpb"] = np.array([[bent[(h, r, RADIUS)] - bent[(h, r, None)] for h in BENT_HEADINGS] for r in (48, 64)])
    print("Curvature shift at R = 100 um: seg_eme | MPB at 48, 64 px/um")
    for i, h in enumerate(BENT_HEADINGS):
        print(f"  {h:5.0f} deg  {data['curv_seg'][i]}  |  {data['curv_mpb'][0, i]}  {data['curv_mpb'][1, i]}")
    checks = [r for r in rows if r["kind"] == "cell"]
    data["biorthogonality"] = np.array([[r["cell"], r["pair"], r["forward"], r["guided"]] for r in checks])
    print("Biorthogonality (cell, |{m+,n-}/-2 - 1|, |{m+,n+}|/2, guided modes):", data["biorthogonality"].tolist())
    out = []
    for n in CELLS:
        hit = find_run("bend100_biaxial_full", n)
        if hit is None:
            print(f"no {n}-cell run")
            continue
        cells, ifaces, wl, _ = eme.load_run(*hit)
        fwd = eme.cascade(cells, ifaces, wl, reflections=False)
        s = eme.cascade(cells, ifaces, wl)
        # The modes are hybrid, so they are followed by index, not by TE fraction: the guided modes of the first and
        # last cell in order of falling index.
        first, last = (np.flatnonzero(c.pml < 0.05)[np.argsort(-c.neff.real[c.pml < 0.05])]
                       for c in (cells[0], cells[-1]))
        gain = max(power_gain(cells, s), power_gain(cells, fwd))
        sigma = min(np.linalg.svd(overlap(i), compute_uv=False)[-1] for i in ifaces)
        a = np.zeros(cells[0].neff.size, complex)
        a[first[0]] = 1
        amp = fwd[2] @ a
        p_out = np.abs(amp) ** 2 * np.real(np.diag(cells[-1].power)) / eme.power(a, cells[0].power)
        out.append([n, gain, sigma, p_out[last[0]], p_out[last[1]], p_out[last[2:]].sum(), 1 - p_out[last].sum(),
                    np.angle(amp[last[0]]), np.abs(s[1] - s[2].T).max()])
        print(f"  {n} cells: gain - 1 = {gain - 1:+.2e}, smallest sigma {sigma:.1e}, first mode {out[-1][3]:.6f}, second "
              f"{out[-1][4]:.4e}, other guided {out[-1][5]:.1e}, radiated {out[-1][6]:.3e}, phase {out[-1][7]:+.5f}, "
              f"|S12 - S21^T| {out[-1][-1]:.1e}")
    data["cascade"] = np.array(out)
    np.savez(DATA / "biaxial.npz", wavelength=WL, radius=RADIUS, cascade_columns=np.array(
        ["cells", "gain", "sigma_min", "mode1", "mode2", "other_guided", "radiated", "phase", "reciprocity"]), **data)
    print(f"saved {DATA / 'biaxial.npz'}")


if __name__ == "__main__":
    main()
