"""Convergence with the number of modes per cell: both x-cut structures with 45 and 60 modes against the 30 of every
other run (120 cells, 20 nm mesh, constant indices).

The projection drops coupling into modes outside the basis, so the power in no guided mode ('missing') and the
TE0 -> TM0 conversion have to be checked against the number of modes. Runs, after the production ones:

    bash slurm/submit_paper_runs.sh mode_count --max-nodes 1

    python -m analysis.mode_count      ->  data/mode_count.json
"""
import json

import numpy as np

from .common import DATA, seg_eme_files, seg_eme_spectrum

STRUCTURES = {"bend100": "bend100_constant_full", "turn30": "turn30_constant_full"}
COUNTS = (45, 60)
CELLS, FINE = 120, "0.02"


def main():
    out = {}
    for name, family in STRUCTURES.items():
        base = seg_eme_spectrum(seg_eme_files(family, CELLS, FINE))
        out[name] = {}
        for n in COUNTS:
            more = seg_eme_spectrum(seg_eme_files(f"{family}_m{n}", CELLS, FINE))
            for wl in sorted(set(more) & set(base)):
                a, b = base[wl], more[wl]
                missing = [1 - s["te0"] - s["tm0"] - s["bound_others"] for s in (a, b)]
                row = dict(te0_30=a["te0"], d_te0=b["te0"] - a["te0"], tm0_30=a["tm0"], d_tm0=b["tm0"] - a["tm0"],
                           missing_30=missing[0], d_missing=missing[1] - missing[0],
                           d_phase=float(np.angle(np.exp(1j * (b["phi"] - a["phi"])))))
                out[name].setdefault(str(n), {})[f"{wl:.3f}"] = row
                print(f"{name} {n} modes, {wl:.3f} um: TE0 {row['te0_30']:.6f} {row['d_te0']:+.1e} | TM0 "
                      f"{row['tm0_30']:.6e} {row['d_tm0']:+.1e} | missing {row['missing_30']:.3e} "
                      f"{row['d_missing']:+.1e} | phase {row['d_phase']:+.1e} rad")
    (DATA / "mode_count.json").write_text(json.dumps(out, indent=1))
    print("saved", DATA / "mode_count.json")


if __name__ == "__main__":
    main()
