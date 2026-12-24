"""Biorthogonality of the computed modes in production-size cells (the saved runs keep the forward modes' Gram matrix,
which is the biorthogonality test only for cells with mirror symmetry along the guide).

For cells without that symmetry (the full x-cut tensor at a general heading), a forward mode pairs only with its own
backward partner under the reciprocity product: {m+, n-} = -2 delta_mn, and {m+, n+} = 0. This script solves a few
cells of each bend with the production settings (read from a saved run) and reports

    full tensor:     max |{m+, n-} / (-2) - delta_mn|   and   max |{m+, n+}| / 2
    diagonal model:  max |<E_m, H_n> - delta_mn|        (the Gram matrix of the forward modes)

over all 30 modes, PML modes included.

    python -m analysis.biorthogonality      ->  data/biorthogonality.npz
"""
import numpy as np

from segmented_eme import eme
from tfln_bend.geometry import bend_cells
from tfln_bend.run_bend import make_grid, solve_cell

from .common import DATA, seg_eme_files, seg_eme_settings

RUNS = {"bend100_constant_full": 120, "bend100_constant_arithmetic": 120,
        "turn30_constant_full": 120, "turn30_constant_arithmetic": 120}
WAVELENGTH = 1.55


def main():
    out = {}
    for family, n in RUNS.items():
        files = seg_eme_files(family, n, "0.02")
        if not files:
            print(f"{family}: no run to take the settings from")
            continue
        st = seg_eme_settings(files[0])
        grid = make_grid(st)
        path = bend_cells(st["radius"], st["num_cells"], turn=st["turn"])
        picks = sorted({0, len(path) // 8, len(path) // 2})        # straight end, inside the ramp, the arc
        rows = []
        for k in picks:
            modes = solve_cell(st, grid, path[k], WAVELENGTH)
            m = modes.neff.size
            if modes.backward is not None and not modes.info.get("mirror_symmetric", True):
                pair = np.abs(modes.reciprocity(modes.backward) / -2 - np.eye(m)).max()
                same = np.abs(modes.reciprocity(modes)).max() / 2
                kind = "reciprocity"
            else:
                pair = np.abs(modes.gram() - np.eye(m)).max()
                same = np.nan
                kind = "gram"
            guided = int(np.sum(modes.pml_fraction() < 0.05))
            rows.append((k, np.degrees(path[k].heading), path[k].curvature, pair, same))
            print(f"{family} cell {k:3d}: heading {np.degrees(path[k].heading):6.2f} deg, curvature "
                  f"{path[k].curvature:.4f}/um, {m} modes ({guided} guided): {kind} residual {pair:.1e}"
                  + (f", forward-forward {same:.1e}" if np.isfinite(same) else ""), flush=True)
        out[family] = np.array(rows)
    DATA.mkdir(exist_ok=True)
    np.savez(DATA / "biorthogonality.npz", wavelength=WAVELENGTH, columns=np.array(
        ["cell", "heading_deg", "curvature_per_um", "pair_residual", "forward_forward"]), **out)
    print(f"saved {DATA / 'biorthogonality.npz'}")


if __name__ == "__main__":
    main()
