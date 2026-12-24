"""The modes of one bend cell (Fig. 2; data/cell_modes.npz from python -m analysis.cell_modes): the R = 100 um arc at
a heading of 45 degrees, 1.55 um, full x-cut tensor.

Left: |E| of TE0 and TM0 (each scaled to a peak of 1). Right: |E+ - sigma_s E-| / 2, half of the difference
between the forward mode and the mirrored backward one, where E- is the backward partner from the left eigenvectors and
sigma_s the mirror operation (Et, Es) -> (Et, -Es). It vanishes for a cell with mirror symmetry along s (the diagonal model); with eps_su
it reaches the size shown, and it equals the full tensor's change from the diagonal model's mode to within ~10 %.

    python -m figures.cell_modes      ->  figures/out/cell_modes.pdf
"""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon

from analysis.common import DATA

from . import style
from .style import INK2, plt

SEQUENTIAL = LinearSegmentedColormap.from_list("seg_eme_blue", ["#ffffff", "#cfe3fa", "#7fb3ee", "#257de0",
                                                                "#14508f", "#0a2a4d"])


def fields(d, prefix):
    return np.stack([d[f"{prefix}_{c}"] for c in ("Ex", "Ey", "Ez")])


def odd_part(d, band):
    """|E+ - M E-| / 2 with the backward mode phased to the mirrored forward one."""
    f = fields(d, f"full_{band}")
    b = fields(d, f"full_{band}_back")
    b[2] = -b[2]
    phase = np.vdot(b.ravel(), f.ravel())
    b = b * phase / abs(phase)
    return np.sqrt((np.abs(f - b) ** 2).sum(0)) / 2


def outline(ax, d):
    wt, wb, h, t = (float(d[k]) for k in ("top_width", "base_width", "etch_depth", "slab_thickness"))
    x = d["x"]
    for xy in ([(x[0], -t), (x[-1], -t)], [(x[0], 0), (-wb / 2, 0), (-wt / 2, h), (wt / 2, h), (wb / 2, 0), (x[-1], 0)]):
        xy = np.array(xy)
        ax.plot(xy[:, 0], xy[:, 1], color=INK2, lw=0.5, zorder=3)


def main():
    d = np.load(DATA / "cell_modes.npz")
    x, y = d["x"], d["y"]
    fig, axes = plt.subplots(2, 2, figsize=(style.ONE_COLUMN, 2.1), sharex=True, sharey=True,
                             gridspec_kw=dict(wspace=0.1, hspace=0.1))
    odd = {band: odd_part(d, band) for band in ("te0", "tm0")}
    odd_max = max(v.max() for v in odd.values())
    for row, band in enumerate(("te0", "tm0")):
        mag = np.sqrt((np.abs(fields(d, f"full_{band}")) ** 2).sum(0))
        im0 = axes[row, 0].pcolormesh(x, y, mag.T, cmap=SEQUENTIAL, vmin=0, vmax=1, shading="auto", rasterized=True)
        im1 = axes[row, 1].pcolormesh(x, y, odd[band].T, cmap=SEQUENTIAL, vmin=0, vmax=odd_max, shading="auto",
                                      rasterized=True)
        n = complex(d[f"full_{band}_neff"]).real
        te = float(d[f"full_{band}_te_fraction"])
        axes[row, 0].text(0.02, 0.95, f"{band.upper()[:2]}$_0$  $\\mathit{{n}}_{{eff}}$ {n:.4f}, TE {100 * te:.1f}%",
                          transform=axes[row, 0].transAxes, ha="left", va="top", fontsize=style.NOTE, color="#191919")
        axes[row, 1].text(0.02, 0.95, f"max {odd[band].max():.2f}", transform=axes[row, 1].transAxes, ha="left",
                          va="top", fontsize=style.NOTE, color="#191919")
        for ax in axes[row]:
            outline(ax, d)
    for ax in axes.ravel():
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(-0.75, 1.05)
        ax.set_xticks([-2, -1, 0, 1, 2])
        ax.set_yticks([-0.5, 0, 0.5])
    for ax in axes[1]:
        ax.set_xlabel(style.var("u") + " (µm)")
    for ax in axes[:, 0]:
        ax.set_ylabel(style.var("v") + " (µm)")
    cb0 = fig.colorbar(im0, ax=axes[:, 0], orientation="horizontal", location="top", fraction=0.06, pad=0.07,
                       aspect=25)
    cb1 = fig.colorbar(im1, ax=axes[:, 1], orientation="horizontal", location="top", fraction=0.06, pad=0.07,
                       aspect=25)
    cb0.set_ticks([0, 0.5, 1], labels=["0", "0.5", "1"])
    cb0.ax.get_xticklabels()[-1].set_ha("right")
    cb1.set_ticks([0, 0.04, 0.08], labels=["0", "0.04", "0.08"])
    for cb, label in ((cb0, r"|$\mathbf{E}$|"), (cb1, r"|$\mathbf{E}^+ - \mathit{\sigma}_\mathit{s}\mathbf{E}^-$| / 2")):
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=style.NOTE, length=2)
        cb.ax.get_xticklabels()[0].set_ha("left")       # keep the two bars' end labels apart
        cb.set_label(label, fontsize=style.NOTE, color=INK2, labelpad=3)
        cb.ax.xaxis.set_label_position("top")
    style.save(fig, "cell_modes")


if __name__ == "__main__":
    main()
