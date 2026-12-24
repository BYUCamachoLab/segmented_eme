"""TE0 and TM0 of one bend cell (Fig. 2): the R = 100 um arc at a heading of 45 degrees, 1.55 um, constant indices,
with the full x-cut tensor and with the diagonal model (arithmetic), on the production grid at 20 nm.

The fields are interpolated onto a regular 10 nm grid around the ridge and stored complex, each mode scaled so that
its largest |E| is 1 and its main transverse component is real and positive there. For the full tensor the backward
partner of each mode (from the left eigenvectors) is stored as well: with eps_su != 0 the cell has no mirror symmetry
along s, and the backward mode is not the mirror image (Et, -Es) of the forward one.

    python -m analysis.cell_modes      ->  data/cell_modes.npz      (one solve per model, a few minutes)
"""
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .common import DATA
from .mpb_validation import N_GUESS, NUM_MODES, pick, settings

HEADING = 45.0
RADIUS = 100.0
WL = 1.55
FINE = 0.02
WINDOW = ((-2.2, 2.2), (-0.9, 0.9))
STEP = 0.01


def on_window(modes, index, x, y):
    """Ex, Ey, Ez (lateral u, vertical v, along s) of one mode on the regular window grid."""
    pts = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1)
    out = {}
    for c in ("Ex", "Ey", "Ez"):
        gx, gy = modes.grid.positions(c)
        f = modes.fields[c][index]
        out[c] = (RegularGridInterpolator((gx, gy), f.real)(pts) + 1j * RegularGridInterpolator((gx, gy), f.imag)(pts))
    return out


def normalise(f):
    mag = np.sqrt(sum(np.abs(v) ** 2 for v in f.values()))
    i = np.unravel_index(np.argmax(mag), mag.shape)
    main = max(("Ex", "Ey"), key=lambda c: abs(f[c][i]))
    phase = f[main][i] / abs(f[main][i])
    return {c: v / phase / mag[i] for c, v in f.items()}


def main():
    from segmented_eme import ModeSolver
    from segmented_eme.geometry import bend_transform
    from segmented_eme.smoothing import sample_eps_mu
    from tfln_bend import cells as tc
    from tfln_bend.run_bend import make_grid
    x = np.arange(WINDOW[0][0], WINDOW[0][1] + STEP / 2, STEP)
    y = np.arange(WINDOW[1][0], WINDOW[1][1] + STEP / 2, STEP)
    grid = make_grid(settings(FINE))
    data = dict(x=x, y=y, heading=HEADING, radius=RADIUS, wavelength=WL, fine=FINE,
                top_width=tc.TOP_WIDTH, base_width=tc.BASE_WIDTH, etch_depth=tc.ETCH_DEPTH,
                slab_thickness=tc.SLAB_THICKNESS)
    for model in ("full", "arithmetic"):
        ln, oxide, clad = tc.materials("constant", np.radians(HEADING), model)
        eps, mu = sample_eps_mu(tc.ridge_cross_section(ln, oxide=oxide, cladding=clad), grid, wavelength=WL)
        eps, mu = bend_transform(eps, grid, 1 / RADIUS), bend_transform(mu, grid, 1 / RADIUS)
        modes = ModeSolver(grid, eps, mu).solve(WL, NUM_MODES, N_GUESS, backward=(model == "full"))
        te = modes.te_fraction()
        for name, i in zip(("te0", "tm0"), pick(modes)):
            f = normalise(on_window(modes, i, x, y))
            for c, v in f.items():
                data[f"{model}_{name}_{c}"] = v
            data[f"{model}_{name}_neff"] = modes.neff[i]
            data[f"{model}_{name}_te_fraction"] = te[i]
            if modes.backward is not None:
                b = on_window(modes.backward, i, x, y)
                # Scale the backward mode like its forward partner, then compare with the mirror image (Et, -Es).
                mag = np.sqrt(sum(np.abs(v) ** 2 for v in b.values())).max()
                k = np.unravel_index(np.argmax(np.abs(f["Ex"]) + np.abs(f["Ey"])), f["Ex"].shape)
                main = max(("Ex", "Ey"), key=lambda c: abs(f[c][k]))
                phase = b[main][k] / abs(b[main][k])
                for c, v in b.items():
                    data[f"{model}_{name}_back_{c}"] = v / phase / mag
                data[f"{model}_{name}_back_neff"] = modes.backward.neff[i]
            print(f"{model:10s} {name}: n_eff {modes.neff[i]:.6f}, TE fraction {te[i]:.4f}", flush=True)
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / "cell_modes.npz", **data)
    print(f"saved {DATA / 'cell_modes.npz'}")


if __name__ == "__main__":
    main()
