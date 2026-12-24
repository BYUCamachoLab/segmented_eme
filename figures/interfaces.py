"""Interface stability (data/interfaces.npz from python -m analysis.interfaces):

(a) the smallest singular value of each interface's overlap along the R = 30 um turn: it falls to round-off in the
    clothoid ramps, where a mode near the PML leaves the cell's mode window and has no partner across the interface;
(b, c) the largest power gain of the cascaded S-matrix, max P_out / P_in over every input, against the number of
    cells, for the projection, mode matching and the polar correction (mirror-symmetric cells only): above 1 the
    cascade creates power.

    python -m figures.interfaces      ->  figures/out/interfaces.pdf
"""
import numpy as np

from analysis.common import DATA

from . import style
from .style import INK2, PLAIN, POLAR, SEG_EME, SHADE, plt

METHODS = (("plain", PLAIN, "o", "mode\nmatching"), ("polar", POLAR, "D", "polar\ncorrection"),
           ("project", SEG_EME, "s", "projection"))


def sigma_panel(ax, d, n=120):
    for lo, hi in ((0, 22.5), (157.5, 180)):
        ax.axvspan(lo, hi, color=SHADE, lw=0, zorder=0)
    for x, text in ((11.25, "ramp"), (90, "arc"), (168.75, "ramp")):
        ax.text(x, 0.015, text, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=style.NOTE,
                color=INK2)
    for family, color, filled, label in (("turn30_control", INK2, False, "control crystal"),
                                         ("turn30_constant_full", SEG_EME, True, "x-cut LN")):
        key = f"{family}_c{n}"
        if f"{key}_sigma_min" not in d.files:
            continue
        ax.semilogy(np.degrees(d[f"{key}_heading"]), d[f"{key}_sigma_min"], "o" if not filled else "s", ms=3.2,
                    mfc=color if filled else "none", mec=color, mew=0.8, ls="none", label=label)
    ax.set_xlim(-5, 185)
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_ylim(1e-17, 30)
    ax.set_yticks([1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1])
    ax.set_xlabel("Heading (deg)")
    ax.set_ylabel("Smallest singular value of " + style.var("O"))
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.42), handletextpad=0.3, title=f"Turn, {n} cells",
              title_fontsize=style.NOTE)


def cascade_panel(ax, d, family, title):
    cells = d[f"{family}_cells"] if f"{family}_cells" in d.files else np.array([])
    style.reference_line(ax, 1.0, "unit gain", x_text=0.02, va="top", ha="left", gap=4)
    ends = {}
    for method, color, marker, name in METHODS:
        if not cells.size:
            break
        y = np.array([float(d[f"{family}_c{c}_{method}_gain"]) for c in cells])
        ax.loglog(cells, y, "-", marker=marker, color=color, mfc=color, mec="white", mew=0.6, ms=4.5,
                  zorder=3 if method == "project" else 2)
        ends[method] = (cells[-1], y[-1], name)
    # Direct labels at the right ends; methods that end on the passive bound share one label.
    passive = [m for m, (_, y, _) in ends.items() if y <= 1.001]
    for method, (x, y, name) in ends.items():
        if method in passive and method != passive[-1]:
            continue
        text = " and\n".join(ends[m][2].replace("\n", " ") for m in passive) if method in passive else name
        lift = 3 if method in passive else 9 if len(passive) > 1 else 0      # keep the labels of panel (c) apart
        ax.annotate(text, (x, y), xytext=(4, lift), textcoords="offset points",
                    ha="left", va="bottom" if method in passive else "center", fontsize=style.NOTE, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks([30, 60, 120, 240, 480])
    ax.set_xticklabels(["30", "60", "120", "240", "480"])
    ax.minorticks_off()
    ax.set_xlim(24, 2400)
    ax.set_ylim(1e-5, 1e40)
    ax.set_yticks([1, 1e10, 1e20, 1e30])
    ax.set_xlabel("Number of cells")
    ax.set_title(title, loc="left", color=INK2, fontsize=style.NOTE)


def main():
    d = np.load(DATA / "interfaces.npz", allow_pickle=True)
    fig, axes = plt.subplots(1, 3, figsize=(style.TWO_COLUMN, 2.1),
                             gridspec_kw=dict(width_ratios=[1.25, 1, 1], wspace=0.38))
    sigma_panel(axes[0], d)
    cascade_panel(axes[1], d, "turn30_control", "Turn, control crystal")
    cascade_panel(axes[2], d, "bend100_constant_arithmetic", "Bend, diagonal model")
    axes[1].set_ylabel("Largest power gain")
    axes[2].tick_params(labelleft=False)
    for ax, letter in zip(axes, "abc"):
        style.panel_label(ax, letter)
    style.save(fig, "interfaces")


if __name__ == "__main__":
    main()
