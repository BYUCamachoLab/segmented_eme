"""The default factorization (MKL PARDISO) against SuperLU, which the production runs used: each rerun in
runs/seg_eme_bench/ (slurm/submit_cost_benchmark.sh, one wavelength) against the same wavelength of its production
file in runs/seg_eme/. Compared: TE0 and TM0 power and arg S21 of both cascades (forward-only and bidirectional),
and every stored array (largest difference relative to the array's largest entry).

    python -m analysis.backend_check      ->  data/backend_check.json
"""
import glob
import json
from pathlib import Path

import numpy as np

from .common import DATA, RUNS


def s21(b):
    v = b["s21_te0"]
    return complex(*v) if isinstance(v, list) else complex(v)


def compare(ref_path, new_path):
    out = {}
    with np.load(ref_path, allow_pickle=True) as ref, np.load(new_path, allow_pickle=True) as new:
        for cascade in ("project_forward", "project"):
            a, b = (json.loads(str(d["budgets"]))[0][cascade] for d in (ref, new))
            out[cascade] = dict(te0=b["te0"] - a["te0"], tm0_rel=b["tm0"] / a["tm0"] - 1,
                                phase=float(np.angle(s21(b) / s21(a))))
        arrays = {}
        for k in ref.files:
            if k in ("settings", "budgets"):
                continue
            x, y = np.asarray(ref[k]), np.asarray(new[k])
            if x.dtype == object:
                continue
            if x.ndim and x.shape[0] > y.shape[0] and x.shape[1:] == y.shape[1:]:
                x = x[:y.shape[0]]
            if x.shape == y.shape and x.size:
                arrays[k] = float(np.max(np.abs(x - y)) / (np.max(np.abs(x)) or 1.0))
        out["arrays"] = arrays
    return out


def main():
    results = {}
    for new_path in sorted(glob.glob(str(RUNS / "seg_eme_bench" / "**" / "*.npz"), recursive=True)):
        name = Path(new_path).name
        ref_path = RUNS / "seg_eme" / name
        if not ref_path.exists():
            continue
        r = compare(ref_path, new_path)
        layout = Path(new_path).parent.name
        name = f"{name[:-4]} ({layout})" if layout != "seg_eme_bench" else name[:-4]
        results[name] = r
        f = r["project_forward"]
        worst = max(r["arrays"].items(), key=lambda kv: kv[1])
        print(f"{name:54s} TE0 {f['te0']:+.1e}  TM0 {f['tm0_rel']:+.1e} (rel)  arg S21 {f['phase']:+.1e} rad  "
              f"| arrays: worst {worst[0]} {worst[1]:.1e}")
    if results:
        te0 = max(abs(r[c]["te0"]) for r in results.values() for c in ("project_forward", "project"))
        tm0 = max(abs(r[c]["tm0_rel"]) for r in results.values() for c in ("project_forward", "project"))
        ph = max(abs(r[c]["phase"]) for r in results.values() for c in ("project_forward", "project"))
        print(f"\nlargest over all runs: TE0 {te0:.1e}, TM0 {tm0:.1e} relative, arg S21 {ph:.1e} rad")
        DATA.mkdir(exist_ok=True)
        with open(DATA / "backend_check.json", "w") as fh:
            json.dump(dict(largest=dict(te0=te0, tm0_rel=tm0, phase=ph), runs=results), fh, indent=1)
        print(f"saved {DATA / 'backend_check.json'}")


if __name__ == "__main__":
    main()
