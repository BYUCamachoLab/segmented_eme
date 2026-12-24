"""seg_eme's cross-sections against MPB (Fig. 4 and Table II), constant indices:

- the straight ridge's TE0 and TM0 indices with the full x-cut tensor at the nine headings of
  references/mpb/straight_index.py (every 15 degrees, plus 26.6 and 63.4), at 1.50, 1.55 and 1.60 um, against MPB's
  mean over 112, 128 and 160 px/um (its half-range is the reference's spread);
- the diagonal model's change, arithmetic minus full tensor, at every 15 degrees at 1.55 um, against MPB at 64 px/um;
- the R = 100 um curvature shift, bent minus straight on the same grid, at 0, 45 and 90 degrees, full tensor and
  diagonal model, at 1.55 um, against MPB at 32, 48 and 64 px/um (references/mpb/bent_index.py).

seg_eme solves on the production grid (tfln_bend.run_bend.make_grid with the paper's domain and PML) at 20 and 10 nm
(coarse 100 and 50 nm), extrapolated in mesh as for the bends, P(10) + [P(10) - P(20)] / 3. TE0 and TM0 are the
highest-index TE- and TM-like modes with < 5 % of |E|^2 in the PML.

    python -m analysis.mpb_validation --solve --workers 16   ->  runs/seg_eme/cross_sections.jsonl
                                                                 (sbatch slurm/run_solves.sbatch analysis.mpb_validation)
    python -m analysis.mpb_validation                        ->  data/mpb_validation.npz
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .common import DATA, RUNS, load_jsonl, mesh_limit

HEADINGS = (0.0, 15.0, 26.56505117707799, 30.0, 45.0, 60.0, 63.43494882292201, 75.0, 90.0)
MODEL_HEADINGS = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0)
BENT_HEADINGS = (0.0, 45.0, 90.0)
WAVELENGTHS = (1.50, 1.55, 1.60)
WL = 1.55
RADIUS = 100.0
FINES = (0.02, 0.01)
MPB_EXACT = (112, 128, 160)
MPB_BENT = (32, 48, 64)
OUT = RUNS / "seg_eme" / "cross_sections.jsonl"
NUM_MODES, N_GUESS = 6, 1.95


def settings(fine):
    from tfln_bend import cells as tc
    return dict(fine=fine, coarse=0.1 if fine >= 0.02 else 0.05, x_inner=3.0, x_outer=8.0, y_min=-2.3, y_max=2.6,
                pml=1.0, materials="constant", ln_index=list(tc.LN_INDEX), fit_band=[1.5, 1.6])


def cases():
    out = [(h, wl, f, "full", None) for wl in WAVELENGTHS for h in HEADINGS for f in FINES]
    out += [(h, WL, f, "arithmetic", None) for h in MODEL_HEADINGS for f in FINES]
    out += [(h, WL, f, m, RADIUS) for h in BENT_HEADINGS for m in ("full", "arithmetic") for f in FINES]
    return sorted(out, key=lambda c: (c[2], c[3] != "full"))     # 10 nm and full tensor first: the longest solves


def pick(modes):
    """(TE0, TM0) indices: the highest-index TE- and TM-like modes with < 5 % of |E|^2 in the PML."""
    n, te, ok = modes.neff.real, modes.te_fraction(), modes.pml_fraction() < 0.05
    te_like = [i for i in range(n.size) if ok[i] and te[i] >= 0.5]
    tm_like = [i for i in range(n.size) if ok[i] and te[i] < 0.5]
    return max(te_like, key=lambda i: n[i]), max(tm_like, key=lambda i: n[i])


def solve(case):
    from segmented_eme import ModeSolver
    from segmented_eme.geometry import bend_transform
    from segmented_eme.smoothing import sample_eps_mu
    from tfln_bend import cells as tc
    from tfln_bend.run_bend import make_grid
    heading, wl, fine, model, radius = case
    t0 = time.time()
    st = settings(fine)
    grid = make_grid(st)
    ln, oxide, clad = tc.materials("constant", np.radians(heading), model)
    eps, mu = sample_eps_mu(tc.ridge_cross_section(ln, oxide=oxide, cladding=clad), grid, wavelength=wl)
    if radius:
        eps, mu = bend_transform(eps, grid, 1 / radius), bend_transform(mu, grid, 1 / radius)
    modes = ModeSolver(grid, eps, mu).solve(wl, NUM_MODES, N_GUESS)
    i, j = pick(modes)
    te = modes.te_fraction()
    return dict(heading=heading, wl=wl, fine=fine, model=model, radius=radius, formulation=modes.formulation,
                te0=[float(modes.neff[i].real), float(modes.neff[i].imag)],
                tm0=[float(modes.neff[j].real), float(modes.neff[j].imag)],
                te_fraction_te0=float(te[i]), te_fraction_tm0=float(te[j]), points=grid.size,
                seconds=time.time() - t0)


def run_solves(workers):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    todo = cases()
    print(f"{len(todo)} solves on {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(solve, todo):
            print("RESULT " + json.dumps(row), flush=True)
            with open(OUT, "a") as f:
                f.write(json.dumps(row) + "\n")


# Analysis -----------------------------------------------------------------------------------------------------------

def key(theta):
    return round(float(theta), 3)


def seg_eme_rows():
    rows = [json.loads(line) for line in open(OUT) if line.strip()]
    return {(key(r["heading"]), r["wl"], r["fine"], r["model"], r["radius"]): r for r in rows}


def seg_index(by, heading, wl, model="full", radius=None):
    """(TE0, TM0) real indices extrapolated in mesh, and at each mesh."""
    out = []
    for band in ("te0", "tm0"):
        v = [by[(key(heading), wl, f, model, radius)][band][0] for f in FINES]
        out.append((float(mesh_limit(*v)), v))
    return out


def mpb_straight():
    rows = [r for r in load_jsonl("mpb/straight_index.jsonl") if r.get("materials", "constant") == "constant"]
    exact = {}
    for r in rows:
        if r["model"] == "full" and r["res"] in MPB_EXACT:
            exact.setdefault((key(r["theta"]), r["wl"]), []).append((r["n1"], r["n2"]))
    exact = {k: (np.mean(v, axis=0), np.ptp(v, axis=0) / 2) for k, v in exact.items()}
    models = {(key(r["theta"]), r["model"]): (r["n1"], r["n2"]) for r in rows if r["res"] == 64 and r["wl"] == WL}
    return exact, models


def mpb_bent():
    rows = load_jsonl("mpb/bent_index.jsonl")
    by = {(key(r["theta"]), r["model"], r["res"], r["radius"]): (r["n1"], r["n2"]) for r in rows}
    out = {}
    for (theta, model, res, radius), n in by.items():
        if radius is None:
            continue
        straight = by.get((theta, model, res, None))
        if straight is not None:
            out[(theta, model, res)] = (n[0] - straight[0], n[1] - straight[1])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solve", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    if args.solve:
        run_solves(args.workers)
        return
    by = seg_eme_rows()
    exact, models = mpb_straight()
    bent = mpb_bent()
    data = dict(headings=np.array(HEADINGS), wavelengths=np.array(WAVELENGTHS), fines=np.array(FINES),
                mpb_resolutions=np.array(MPB_EXACT))
    shape = (len(WAVELENGTHS), len(HEADINGS))
    for name in ("seg_te0", "seg_tm0", "seg_te0_20nm", "seg_tm0_20nm", "seg_te0_10nm", "seg_tm0_10nm",
                 "mpb_te0", "mpb_tm0", "mpb_te0_spread", "mpb_tm0_spread", "te_fraction_te0", "te_fraction_tm0"):
        data[name] = np.full(shape, np.nan)
    print("Straight ridge, full tensor: seg_eme (20, 10 nm -> 0) minus MPB (mean of 112/128/160 px/um, +- half-range)")
    print(f"{'wl':>5} {'theta':>6} | {'TE0 seg':>9} {'MPB':>9} {'+-':>7} {'diff':>9} | {'TM0 seg':>9} {'MPB':>9} "
          f"{'+-':>7} {'diff':>9} | TE frac")
    for a, wl in enumerate(WAVELENGTHS):
        for b, h in enumerate(HEADINGS):
            try:
                (te, te_raw), (tm, tm_raw) = seg_index(by, h, wl)
            except KeyError:
                continue
            (m1, m2), (s1, s2) = exact[(key(h), wl)]
            fine = by[(key(h), wl, FINES[1], "full", None)]
            vals = dict(seg_te0=te, seg_tm0=tm, seg_te0_20nm=te_raw[0], seg_te0_10nm=te_raw[1],
                        seg_tm0_20nm=tm_raw[0], seg_tm0_10nm=tm_raw[1], mpb_te0=m1, mpb_tm0=m2, mpb_te0_spread=s1,
                        mpb_tm0_spread=s2, te_fraction_te0=fine["te_fraction_te0"],
                        te_fraction_tm0=fine["te_fraction_tm0"])
            for k, v in vals.items():
                data[k][a, b] = v
            print(f"{wl:5.2f} {h:6.2f} | {te:9.6f} {m1:9.6f} {s1:7.1e} {te - m1:+9.2e} | {tm:9.6f} {m2:9.6f} "
                  f"{s2:7.1e} {tm - m2:+9.2e} | {fine['te_fraction_te0']:.3f} {fine['te_fraction_tm0']:.3f}")
    for band in ("te0", "tm0"):
        d = data[f"seg_{band}"] - data[f"mpb_{band}"]
        print(f"  {band.upper()} difference over all headings and wavelengths: {np.nanmin(d):+.2e} to "
              f"{np.nanmax(d):+.2e}; MPB spread up to {np.nanmax(data[f'mpb_{band}_spread']):.1e}")

    print(f"\nDiagonal model (arithmetic) minus full tensor at {WL} um: seg_eme (20, 10 nm -> 0) against MPB at 64 px/um")
    print(f"{'theta':>6} | {'TE0 seg':>9} {'MPB':>9} | {'TM0 seg':>9} {'MPB':>9}")
    diag = {k: np.full(len(MODEL_HEADINGS), np.nan) for k in ("seg_te0", "seg_tm0", "mpb_te0", "mpb_tm0")}
    for b, h in enumerate(MODEL_HEADINGS):
        try:
            (fa, _), (ma, _) = seg_index(by, h, WL, "arithmetic")
            (ff, _), (mf, _) = seg_index(by, h, WL, "full")
        except KeyError:
            continue
        pa, pf = models.get((key(h), "arithmetic")), models.get((key(h), "full"))
        diag["seg_te0"][b], diag["seg_tm0"][b] = fa - ff, ma - mf
        if pa and pf:
            diag["mpb_te0"][b], diag["mpb_tm0"][b] = pa[0] - pf[0], pa[1] - pf[1]
        print(f"{h:6.1f} | {fa - ff:+9.2e} {diag['mpb_te0'][b]:+9.2e} | {ma - mf:+9.2e} {diag['mpb_tm0'][b]:+9.2e}")
    data.update({f"diag_{k}": v for k, v in diag.items()}, model_headings=np.array(MODEL_HEADINGS))

    print(f"\nR = {RADIUS:g} um curvature shift (bent minus straight) at {WL} um: seg_eme at 20, 10 nm and -> 0; MPB at "
          f"{', '.join(map(str, MPB_BENT))} px/um")
    for model in ("full", "arithmetic"):
        seg = np.full((2, len(BENT_HEADINGS)), np.nan)
        seg_raw = np.full((2, 2, len(BENT_HEADINGS)), np.nan)
        mpb = np.full((2, len(MPB_BENT), len(BENT_HEADINGS)), np.nan)
        for b, h in enumerate(BENT_HEADINGS):
            try:
                bent_idx = seg_index(by, h, WL, model, RADIUS)
                straight_idx = seg_index(by, h, WL, model)
            except KeyError:
                continue
            for band in (0, 1):
                seg[band, b] = bent_idx[band][0] - straight_idx[band][0]
                seg_raw[band, :, b] = np.subtract(bent_idx[band][1], straight_idx[band][1])
                for c, res in enumerate(MPB_BENT):
                    if (key(h), model, res) in bent:
                        mpb[band, c, b] = bent[(key(h), model, res)][band]
            print(f"  {model:10s} {h:4.0f} deg  TE0 {seg_raw[0, 0, b]:+.3e} {seg_raw[0, 1, b]:+.3e} -> "
                  f"{seg[0, b]:+.3e} | MPB {' '.join(f'{v:+.3e}' for v in mpb[0, :, b])}   "
                  f"TM0 {seg[1, b]:+.3e} | MPB {' '.join(f'{v:+.3e}' for v in mpb[1, :, b])}")
        data.update({f"curv_{model}_seg": seg, f"curv_{model}_seg_raw": seg_raw, f"curv_{model}_mpb": mpb})
    data.update(bent_headings=np.array(BENT_HEADINGS), mpb_bent_resolutions=np.array(MPB_BENT), radius=RADIUS)
    rows = list(by.values())
    data["solve_seconds"] = np.array([[r["fine"], r["model"] == "full" and r["formulation"] == "4N", r["seconds"]]
                                      for r in rows])
    DATA.mkdir(exist_ok=True)
    np.savez(DATA / "mpb_validation.npz", **data)
    print(f"\nsaved {DATA / 'mpb_validation.npz'}")


if __name__ == "__main__":
    main()
