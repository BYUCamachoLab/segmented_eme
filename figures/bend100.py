"""The R = 100 um bend (data/bend100_<materials>.npz from python -m analysis.bend100), one row per set of materials:

(a) the TE0 -> TE0 phase of seg_eme minus Meep's (grid dispersion removed) and minus the semi-analytic model, with the
    desired tolerance of 0.01 rad shaded;
(b) the group index over the bend;
(c) where TE0's power goes: TM0 with the full tensor and with the diagonal model (constant indices only), and all
    other loss (1 - TE0 - TM0: other bound modes, radiation and reflection).

The rows share their symbols, so only the first row carries legends.

    python -m figures.bend100                          ->  figures/out/bend100.pdf (constant indices, then dispersive)
    python -m figures.bend100 --materials constant     ->  figures/out/bend100_constant.pdf (one row)
"""
import argparse

import numpy as np

from analysis.common import DATA

from . import style
from .style import INK, INK2, MEEP, SEG_EME, SHADE, plt

TOLERANCE = 0.01    # rad, the desired tolerance for the cavity model
ROW_TITLES = {"constant": "Constant refractive indices", "table": "Dispersive, tabulated indices",
              "fit": "Dispersive materials"}
ROW_HEIGHT = 2.05    # in, per row of a multi-row figure


def wrap(x):
    return np.angle(np.exp(1j * x))


def draw_row(axes, d, legends):
    ax_a, ax_b, ax_c = axes
    wl = d["wavelength_um"]
    have_meep = np.isfinite(d["meep_corrected_phase_on_wl"]).any()

    ax_a.axhspan(-TOLERANCE, TOLERANCE, color=SHADE, lw=0, zorder=0)
    ax_a.text(0.02, 0.5 - TOLERANCE / 0.08 / 2, "desired tolerance", transform=ax_a.transAxes, fontsize=style.NOTE,
              color=INK2, va="center")
    ax_a.axhline(0, color=INK2, lw=0.6, zorder=1)
    if have_meep:
        ax_a.plot(wl, wrap(d["phase"] - d["meep_corrected_phase_on_wl"]), "-", marker="s", color=MEEP, mfc=MEEP,
                  mec="white", mew=0.6, ms=4, label="FDTD, corrected")
    ax_a.plot(wl, wrap(d["phase"] - d["semi_analytic_phase_on_wl"]), "--", marker="o", color=INK2, mfc="white",
              mec=INK2, mew=0.8, ms=3.5, lw=1.0, label="semianalytic model")
    ax_a.set_ylim(-0.04, 0.04)
    ax_a.set_ylabel("EME phase − reference (rad)")

    ax_b.plot(wl, d["group_index"], "-", marker="s", color=SEG_EME, mfc=SEG_EME, mec="white", mew=0.6, ms=4,
              label="EME")
    if have_meep:
        ax_b.plot(wl, d["meep_group_index_on_wl"], "-", color=MEEP, label="FDTD, corrected")
    ax_b.plot(wl, d["semi_analytic_group_index_on_wl"], "--", color=INK2, lw=1.0, label="semianalytic model")
    ax_b.ticklabel_format(axis="y", useOffset=False)
    ax_b.set_ylabel("Group index")

    ax_c.semilogy(wl, d["tm0"], "-", marker="s", color=SEG_EME, mfc=SEG_EME, mec="white", mew=0.6, ms=4,
                  label="TM$_0$, full tensor")
    if d["diag_wavelength_um"].size:
        ax_c.semilogy(d["diag_wavelength_um"], d["diag_tm0"], "--", marker="o", color=SEG_EME, mfc="white",
                      mec=SEG_EME, mew=0.8, ms=3.5, lw=1.0, label="TM$_0$, diagonal model")
    other = 1 - d["te0"] - d["tm0"]
    ax_c.semilogy(wl, other, ":", color=INK2, lw=1.4, label="all other loss")
    ax_c.set_ylabel("Relative power")
    ax_c.set_ylim(1e-5, 5e-2)

    if legends:
        ax_a.legend(loc="lower left", handletextpad=0.4)
        ax_b.legend(loc="best", handletextpad=0.4)
        ax_c.legend(loc="center left", bbox_to_anchor=(0.0, 0.36), handletextpad=0.4)

    for ax in axes:
        ax.set_xlim(wl[0] - 0.003, wl[-1] + 0.003)
        ax.set_xticks([1.50, 1.525, 1.55, 1.575, 1.60])
        ax.set_xticklabels(["1.50", "", "1.55", "", "1.60"])
        ax.set_xlabel("Wavelength (µm)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--materials", nargs="+", default=["constant", "fit"])
    args = ap.parse_args(argv)
    rows = len(args.materials)
    titled = rows > 1
    if titled:      # tight margins (cropped on save anyway) so each row's axes keep the one-row height
        size, grid = ROW_HEIGHT * rows + 0.25, dict(wspace=0.42, hspace=0.55, top=0.95, bottom=0.07)
    else:
        size, grid = 2.35, dict(wspace=0.42)
    fig, axes = plt.subplots(rows, 3, figsize=(style.TWO_COLUMN, size), squeeze=False, gridspec_kw=grid)
    letters = iter("abcdefghi")
    for r, materials in enumerate(args.materials):
        d = np.load(DATA / f"bend100_{materials}.npz", allow_pickle=True)
        draw_row(axes[r], d, legends=(r == 0))
        for ax in axes[r]:
            style.panel_label(ax, next(letters))
        if titled:
            # Row title above the row, left-aligned with the row's first axis label.
            axes[r, 0].annotate(ROW_TITLES.get(materials, materials), xy=(0, 1), xycoords="axes fraction",
                                xytext=(-34, 16), textcoords="offset points", ha="left", va="bottom", fontsize=8.3,
                                fontweight="bold", color=INK)
    style.save(fig, "bend100" if titled else f"bend100_{args.materials[0]}")


if __name__ == "__main__":
    main()
