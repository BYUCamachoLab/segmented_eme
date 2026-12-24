"""A biaxial film whose tensor has all six elements, against MPB (Fig. 6; data/biaxial.npz from python -m
analysis.biaxial): the two guided modes of the straight ridge, at 1.55 um, against heading.

(a) the effective indices, seg_eme with the full tensor and with the diagonal model, and MPB;
(b) seg_eme (extrapolated in mesh) minus MPB (mean of 112/128/160 px/um), with MPB's half-range as bands.

    python -m figures.biaxial             ->  figures/out/biaxial.pdf
"""
import numpy as np

from analysis.common import DATA

from . import style
from .style import INK2, SEG_EME, plt

MODES = (("s", "mode 1"), ("^", "mode 2"))


def main():
    d = np.load(DATA / "biaxial.npz", allow_pickle=True)
    h = d["headings"]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(style.ONE_COLUMN, 1.95), gridspec_kw=dict(wspace=0.62))
    for k, (marker, name) in enumerate(MODES):
        first = k == 0
        ax_a.plot(h, d["mpb"][:, k], "--", color=INK2, lw=1.0, zorder=2, label="MPB" if first else None)
        ax_a.plot(h, d["diag"][:, k], marker, mfc="white", mec=SEG_EME, mew=0.9, ms=4, ls="none", zorder=3,
                  label="EME, diagonal" if first else None)
        ax_a.plot(h, d["seg"][:, k], marker, color=SEG_EME, mec="white", mew=0.6, ms=5, ls="none", zorder=4,
                  label="EME, full tensor" if first else None)
    ax_a.set_ylim(1.84, 2.06)
    ax_a.set_yticks([1.85, 1.90, 1.95, 2.00])
    ax_a.set_ylabel("Effective index")
    ax_a.text(77, 1.968, "mode 1", fontsize=style.NOTE, color=INK2, ha="center", va="top")
    ax_a.text(62, 1.892, "mode 2", fontsize=style.NOTE, color=INK2, ha="center", va="bottom")
    ax_a.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.04), handletextpad=0.4, labelspacing=0.25, fontsize=style.NOTE)

    spread = 1e5 * d["mpb_spread"].max(0)
    ax_b.axhspan(-spread.max(), spread.max(), color="#e4e4e4", lw=0, zorder=0)
    ax_b.text(75, 0, "MPB variation", ha="center", va="center", fontsize=style.NOTE, color=INK2)
    for k, (marker, name) in enumerate(MODES):
        diff = 1e5 * (d["seg"][:, k] - d["mpb"][:, k])
        ax_b.plot(h, diff, marker, color=SEG_EME, mec="white", mew=0.6, ms=5, ls="none", zorder=3)
        ax_b.annotate(name, (h[2:4].mean(), diff[2:4].mean()), xytext=(0, 5), textcoords="offset points", ha="center",
                      va="bottom", fontsize=style.NOTE, color=INK2)
    ax_b.set_ylim(-2.5, 5.5)
    ax_b.set_ylabel(r"$\mathit{n}_\mathrm{EME} - \mathit{n}_\mathrm{MPB}$ ($10^{-5}$)")
    for ax, letter in ((ax_a, "a"), (ax_b, "b")):
        ax.set_xlim(-10, 160)
        ax.set_xticks([0, 60, 120])
        ax.set_xlabel("Heading " + style.var(r"\theta") + " (deg)")
        style.panel_label(ax, letter)
    style.save(fig, "biaxial")


if __name__ == "__main__":
    main()
