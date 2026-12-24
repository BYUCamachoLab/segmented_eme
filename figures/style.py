"""Shared figure style: IEEE column widths, fonts, and one colour per entity across every figure.

Colours (categorical slots in fixed order, validated for colour-vision deficiency on white): the EME with projection
interfaces is always blue, FDTD (Meep) orange, mode matching aqua, the polar correction yellow; models built from MPB are
dashed reference lines in the secondary ink. Every series also has its own marker or line style, so the figures read
in greyscale print.

Font sizes: the saved figures are cropped to about 0.87 (two columns) and 0.91 (one column) of their nominal width and
scaled to the full width in the paper, so NOTE prints at 8.1-8.5 pt and the axis labels at 9.1-9.6 pt (IEEE asks for about 9-10 pt).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
ONE_COLUMN = 3.5     # in, IEEEtran journal
NOTE = 7.4           # pt: tick labels, legends and annotations
TWO_COLUMN = 7.16

SEG_EME = "#257de0"      # slot 1, blue
MEEP = "#f47230"         # slot 2, orange
PLAIN = "#00b894"        # slot 3, aqua
POLAR = "#f2a600"        # slot 4, yellow
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SHADE = "#f2f2f2"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
    "font.size": 8.3, "axes.titlesize": 8.3, "axes.labelsize": 8.3, "legend.fontsize": NOTE,
    "xtick.labelsize": NOTE, "ytick.labelsize": NOTE,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.axisbelow": True,
    "lines.linewidth": 1.4, "lines.markersize": 4, "lines.solid_capstyle": "round",
    "legend.frameon": False, "legend.handlelength": 1.8,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42,          # embed TrueType fonts (IEEE PDF eXpress)
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold", "mathtext.cal": "Liberation Sans:italic", "mathtext.default": "regular",
})


def var(symbol):
    """A variable in italics, as in the text of the paper."""
    return rf"$\mathit{{{symbol}}}$"


def panel_label(ax, letter, x=-0.02, y=1.02):
    """(a), (b), ... at the top left, outside the axes."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.3, color=INK)


def reference_line(ax, y, label, x_text=0.98, va="bottom", ha="right", gap=3):
    """A dashed horizontal reference in the secondary ink, named at one end, `gap` points above or below it."""
    ax.axhline(y, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.annotate(label, (x_text, y), xycoords=ax.get_yaxis_transform(), xytext=(0, gap if va == "bottom" else -gap),
                textcoords="offset points", ha=ha, va=va, fontsize=NOTE, color=INK2)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    print(f"saved {OUT / name}.pdf/.png")
