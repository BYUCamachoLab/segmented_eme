"""The R = 30 um turn against Meep (data/turn30.npz from python -m analysis.turn30):

(a) TE0 -> TM0 conversion of the x-cut turn: seg_eme (extrapolated in cells and mesh) with the full tensor and with the
    diagonal model, against Meep extrapolated in resolution (its 40 px/um run as a thin line). The mesh and resolution
    steps are peak-aligned (analysis.common.aligned_limit), so the curves end where the shift runs past the data;
(b) the same for the control crystal, whose cells are exact without eps_su;
(c) the power in no guided mode for both crystals.

    python -m figures.turn      ->  figures/out/turn.pdf
"""
import numpy as np

from analysis.common import DATA

from . import style
from .style import INK2, MEEP, SEG_EME, plt

BAND = (1.50, 1.60)     # below it the ports approach TE0/TM0 degeneracy (analysis/turn30.py)


def get(d, key):
    return d[key] if key in d.files else None


def in_band(wl, *ys):
    keep = (wl >= BAND[0] - 1e-9) & (wl <= BAND[1] + 1e-9)
    return (wl[keep],) + tuple(y[keep] for y in ys)


def spectrum_panel(ax, d, case, quantity, with_diagonal=False, label_meep=True, thin=True, marker="s"):
    wl_m = get(d, f"{case}_meep_inf_wl")
    if wl_m is not None:
        r1, r2 = d[f"{case}_meep_inf_from"]
        w, y = in_band(wl_m, d[f"{case}_meep_inf_{quantity}"])
        ax.plot(w, 100 * y, "-", color=MEEP, lw=1.6, label="FDTD, extrapolated" if label_meep else None)
        if thin:
            w, y = in_band(d[f"{case}_meep{r2}_wl"], d[f"{case}_meep{r2}_{quantity}"])
            ax.plot(w, 100 * y, "-", color=MEEP, lw=0.7, alpha=0.6, label=f"FDTD, {r2} px/µm" if label_meep else None)
    wl = get(d, f"{case}_wl")
    if wl is not None:
        w, y = in_band(wl, d[f"{case}_{quantity}"])
        ax.plot(w, 100 * y, marker, color=SEG_EME, mfc=SEG_EME, mec="white", mew=0.6, ms=4.5,
                label="EME, full tensor" if label_meep else None)
    if with_diagonal and get(d, "diagonal_wl") is not None:
        w, y = in_band(d["diagonal_wl"], d[f"diagonal_{quantity}"])
        ax.plot(w, 100 * y, "--", marker="o", color=SEG_EME, mfc="white", mec=SEG_EME, mew=0.8, ms=3.5, lw=1.0,
                label="EME, diagonal model")
    ax.set_xlim(BAND[0] - 0.003, BAND[1] + 0.003)     # room for the end markers
    ax.set_xticks([1.50, 1.525, 1.55, 1.575, 1.60])
    ax.set_xticklabels(["1.50", "", "1.55", "", "1.60"])
    ax.set_xlabel("Wavelength (µm)")


def main():
    d = np.load(DATA / "turn30.npz", allow_pickle=True)
    fig, axes = plt.subplots(1, 3, figsize=(style.TWO_COLUMN, 2.05), gridspec_kw=dict(wspace=0.34))
    spectrum_panel(axes[0], d, "xcut", "tm0", with_diagonal=True)
    axes[0].set_ylabel("Conversion to TM$_0$ (%)")
    axes[0].set_title("x-cut LN", loc="left", color=INK2, fontsize=style.NOTE)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4,
               handletextpad=0.4, columnspacing=1.6)
    spectrum_panel(axes[1], d, "control", "tm0", label_meep=False)
    axes[1].set_title("control crystal", loc="left", color=INK2, fontsize=style.NOTE)
    axes[1].set_ylabel("Conversion to TM$_0$ (%)")
    for case, marker in (("xcut", "s"), ("control", "^")):
        spectrum_panel(axes[2], d, case, "missing", label_meep=False, thin=False, marker=marker)
    axes[2].set_ylabel("Power not in guided modes (%)")
    # Name the two crystals beside their curves, in the empty corners.
    for x, y, text in ((1.541, 2.50, "control crystal"), (1.576, 2.19, "x-cut LN")):
        axes[2].text(x, y, text, ha="center", va="center", fontsize=style.NOTE, color=INK2)
    for ax, letter in zip(axes, "abc"):
        style.panel_label(ax, letter)
    style.save(fig, "turn")


if __name__ == "__main__":
    main()
