"""The R = 30 um turn in the biaxial test film (tfln_bend.biaxial: all six tensor elements nonzero), EME against FDTD.

The guided modes are hybrid, so both methods number them by falling effective index (mode 1, 2, 3) instead of by
polarization; the input is mode 1. Compared are the powers of the three output modes and the power in no guided mode
(in FDTD: 1 - the three modes - the reflection).

EME: runs/seg_eme/turn30_biaxial_full_c<N>_f<h>_w*.npz, bidirectional projection cascade as for the other turns;
2 P(240) - P(120) in the cells at 20 nm, plus the mesh correction (4/3)[P(10 nm) - P(20 nm)] at 120 cells, a cubic in
wavelength through its four points. No peak is in the band, so nothing is aligned.
FDTD: runs/meep/turn_R30_biaxial_res<r>.npz, extrapolated from 30 and 40 px/um (from 20 and 30 as a check).
Source correction: Meep launches the mode profile of the source's centre frequency at all frequencies, and the powers
depend on that centre (1.521 um for the 1.45-1.60 um band). turn_R30_biaxial_source<wl>_res20.npz repeat the 20 px/um run
with the source centred at 1.45 and 1.60 um. Each wavelength is interpolated linearly in the centre, to a source centred at
that wavelength, and the change at 20 px/um is added to the extrapolated powers.

    python -m analysis.biaxial_turn [--workers 4]     ->  data/biaxial_turn.npz
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from segmented_eme import eme

from .common import DATA, RUNS, cells_limit, meep_turn, resolution_limit, seg_eme_files

FAMILY = "turn30_biaxial_full"
COLUMNS = ("mode 1", "mode 2", "mode 3", "no guided mode")
PML_MAX = 0.05      # guided: less than this share of |E|^2 in the PML, as eme.identify


def powers(job):
    """(wavelength, the output powers in COLUMNS' order) of one stored wavelength."""
    path, index = job
    cells, ifaces, wl, _ = eme.load_run(path, index)
    first, last = (np.flatnonzero(c.pml < PML_MAX)[np.argsort(-c.neff.real[c.pml < PML_MAX])]
                   for c in (cells[0], cells[-1]))
    a = np.zeros(cells[0].neff.size, complex)
    a[first[0]] = 1
    s = eme.cascade(cells, ifaces, wl)
    p_in = eme.power(a, cells[0].power)
    out = np.abs(s[2] @ a) ** 2 * np.real(np.diag(cells[-1].power)) / p_in
    reflected = np.abs(s[0] @ a) ** 2 * np.real(np.diag(cells[0].power)) / p_in
    return round(float(wl), 4), [*out[last[:3]], 1 - out[last].sum() - reflected[first].sum()]


def spectrum(pool, cells, fine):
    jobs = []
    for path in seg_eme_files(FAMILY, cells, fine):
        with np.load(path, allow_pickle=True) as d:
            jobs += [(path, i) for i in range(len(np.ravel(d["wavelengths"])))]
    rows = dict(pool.map(powers, jobs))
    wl = np.array(sorted(rows))
    return wl, np.array([rows[w] for w in wl])


def fdtd_powers(path):
    """(wavelengths, powers in COLUMNS' order, centre wavelength of the source) of one turn.py run."""
    with np.load(path, allow_pickle=True) as d:
        wl, p = np.asarray(d["wavelengths"]), np.abs(d["s21"]) ** 2
        missing = 1 - p.sum(axis=0) - np.abs(d["s11"]) ** 2
    return wl, np.column_stack([*p, missing]), 2 / (1 / wl[0] + 1 / wl[-1])


def source_shift(wl):
    """Change of the 20 px/um powers from the source of the 1.45-1.60 um runs to one centred at each wavelength."""
    base_wl, base, base_centre = fdtd_powers(RUNS / "meep" / "turn_R30_biaxial_res20.npz")
    runs = {side: fdtd_powers(RUNS / "meep" / f"turn_R30_biaxial_source{side}_res20.npz") for side in ("1.45", "1.60")}
    shift = np.empty((wl.size, len(COLUMNS)))
    for i, w in enumerate(wl):
        run_wl, run, centre = runs["1.45" if w < base_centre else "1.60"]
        if not run_wl[0] - 1e-9 <= w <= run_wl[-1] + 2.5e-3:      # the 1.45 um run ends 2.4 nm before 1.52 um
            raise ValueError(f"no shifted-source run at {w} um")
        change = [np.interp(w, run_wl, run[:, k]) - np.interp(min(w, run_wl[-1]), base_wl, base[:, k])
                  for k in range(len(COLUMNS))]
        shift[i] = np.array(change) * (w - base_centre) / (centre - base_centre)
    return shift


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    with ProcessPoolExecutor(args.workers) as pool:
        wl, p120 = spectrum(pool, 120, "0.02")
        _, p240 = spectrum(pool, 240, "0.02")
        fine_wl, fine = spectrum(pool, 120, "0.01")
    coarse = cells_limit(p120, p240)
    out = dict(wavelength_um=wl, columns=np.array(COLUMNS), eme_c120=p120, eme_c240=p240, eme_20nm=coarse)
    best = coarse
    if fine_wl.size:
        raw = 4 / 3 * (fine - p120[[int(np.argmin(np.abs(wl - w))) for w in fine_wl]])
        best = coarse + np.column_stack([np.polyval(np.polyfit(fine_wl - 1.525, raw[:, k], fine_wl.size - 1), wl - 1.525)
                                         for k in range(len(COLUMNS))])
        out.update(mesh_wl=fine_wl, mesh_raw=raw)
        print("mesh correction (1e-3) at", fine_wl, "um:", *(f"\n  {c}: {1e3 * raw[:, k].round(6)}"
                                                             for k, c in enumerate(COLUMNS)))
    else:
        print("no 10 nm runs: EME at 20 nm, without the mesh correction")

    meep = meep_turn("turn_R30_biaxial")
    fdtd = {r: np.column_stack([np.interp(wl, m["wl"], m[q]) for q in ("te0", "tm0", "band3", "missing")])
            for r, m in meep.items()}
    limit, check = resolution_limit(fdtd[30], fdtd[40], 30, 40), resolution_limit(fdtd[20], fdtd[30], 20, 30)
    shift = source_shift(wl)
    corrected = limit + shift
    for k, name in enumerate(COLUMNS):
        print(f"\n{name} (1e-3): wl | EME 20 nm, extrapolated | FDTD 20, 30, 40 px/um, 30/40 -> inf (20/30) | EME - FDTD"
              " | FDTD with source correction, EME - FDTD")
        for i, w in enumerate(wl):
            print(f"  {w:.2f} | {1e3 * coarse[i, k]:8.3f} {1e3 * best[i, k]:8.3f} | " +
                  " ".join(f"{1e3 * fdtd[r][i, k]:8.3f}" for r in (20, 30, 40)) +
                  f" {1e3 * limit[i, k]:8.3f} ({1e3 * check[i, k]:8.3f}) | {1e3 * (best[i, k] - limit[i, k]):+.3f}"
                  f" | {1e3 * corrected[i, k]:8.3f} {1e3 * (best[i, k] - corrected[i, k]):+.3f}")
        for lo in (wl[0], 1.50):
            d = 1e3 * np.abs(best[:, k] - limit[:, k])[wl > lo - 1e-9]
            d20 = 1e3 * np.abs(coarse[:, k] - limit[:, k])[wl > lo - 1e-9]
            dc = 1e3 * np.abs(best[:, k] - corrected[:, k])[wl > lo - 1e-9]
            print(f"  largest difference from {lo:.2f} um: {d.max():.3f} (EME at 20 nm: {d20.max():.3f}); "
                  f"with source correction {dc.max():.3f}")
        print(f"  largest difference between the two FDTD extrapolations: {1e3 * np.abs(limit - check)[:, k].max():.3f}")
    out.update(eme=best, fdtd_source_shift=shift, fdtd_corrected=corrected, fdtd_limit=limit, fdtd_limit_20_30=check,
               **{f"fdtd_{r}": v for r, v in fdtd.items()})
    np.savez(DATA / "biaxial_turn.npz", **out)
    print(f"\nsaved {DATA / 'biaxial_turn.npz'}")


if __name__ == "__main__":
    main()
