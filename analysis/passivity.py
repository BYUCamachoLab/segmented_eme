"""Largest power gain (max P_out / P_in over every input) of the projection cascade, for every stored EME run and wavelength.

A passive structure has a gain of at most 1. Each run holds its cells' modes and interface overlaps, so this needs no
new mode solves. The gain is evaluated with the ports' full power matrices (analysis.interfaces.power_gain), with the
interfaces' reflections and without them (the R = 100 um spectra use the cascade without them).

    python -m analysis.passivity --workers 16      ->  data/passivity.json
    sbatch --time=00:20:00 slurm/run_solves.sbatch analysis.passivity --workers 16
"""
import argparse
import json
import re
from multiprocessing import get_context

import numpy as np

from segmented_eme import eme

from .common import DATA, RUNS
from .interfaces import power_gain

NAME = re.compile(r"^(?P<family>.+)_c(?P<cells>\d+)_f(?P<fine>[0-9.]+)_w[0-9.]+$")


def one_file(path):
    rows = []
    with np.load(path, allow_pickle=True) as d:
        wavelengths = np.ravel(d["wavelengths"])
    m = NAME.match(path.stem)
    for i, wl in enumerate(wavelengths):
        cells, ifaces, w, _ = eme.load_run(path, i)
        row = dict(family=m["family"], cells=int(m["cells"]), fine=float(m["fine"]), wavelength=round(float(wl), 4))
        for name, reflections in (("bidirectional", True), ("forward", False)):
            row[name] = power_gain(cells, eme.cascade(cells, ifaces, w, "project", reflections=reflections))
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    files = [p for p in sorted((RUNS / "seg_eme").glob("*.npz")) if NAME.match(p.stem)]
    rows = []
    with get_context("spawn").Pool(args.workers) as pool:
        for r in pool.imap_unordered(one_file, files):
            rows += r
    rows.sort(key=lambda r: (r["family"], r["cells"], r["fine"], r["wavelength"]))
    print(f"{'family':32s} {'cascades':>8s} {'max gain - 1, bidirectional':>28s} {'forward':>12s}")
    for f in sorted({r["family"] for r in rows}):
        s = [r for r in rows if r["family"] == f]
        print(f"{f:32s} {len(s):8d} {max(r['bidirectional'] for r in s) - 1:28.2e} {max(r['forward'] for r in s) - 1:12.2e}")
    print(f"{len(rows)} cascades from {len(files)} files; above 1: "
          f"{sum(r['bidirectional'] > 1 or r['forward'] > 1 for r in rows)}")
    (DATA / "passivity.json").write_text(json.dumps(rows, indent=0))


if __name__ == "__main__":
    main()
