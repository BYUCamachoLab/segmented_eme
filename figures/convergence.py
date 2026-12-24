"""Convergence of seg_eme and Meep on the R = 30 um turn (Fig. 8; data/interfaces.npz and data/turn30.npz):

(a) TE0 -> TM0 conversion at 1.55 um against 1/N for N = 30 ... 480 equal cells (20 nm mesh, projection cascade):
    the points fall on a line (first order in the cell length); the dashed line is the extrapolation through 120
    and 240 cells used for every spectrum;
(b, c) position and height of the TM0 fringe peak against the square of the grid step: seg_eme's mesh at 20 and 10
    nm (each extrapolated in cells), Meep at 20, 30 and 40 px/um (50, 33 and 25 nm); open markers at zero are the
    extrapolations (seg_eme 20/10 nm, Meep 30/40 px/um), dashed lines the straight lines they assume.

    python -m figures.convergence      ->  figures/out/convergence.pdf
"""
import numpy as np

from analysis.common import DATA

from . import style
from .style import INK2, MEEP, SEG_EME, plt

CASES = (("xcut", "turn30_constant_full", "s", "x-cut LN"), ("control", "turn30_control", "^", "control crystal"))


def cells_panel(ax, d):
    for _, family, marker, name in CASES:
        cells = d[f"{family}_cells"]
        y = 100 * np.array([float(d[f"{family}_c{n}_project_tm0"]) for n in cells])
        inv = 1e3 / cells
        ax.plot(inv, y, marker, color=SEG_EME, mfc=SEG_EME, mec="white", mew=0.6, ms=5, ls="-", lw=0.8, zorder=3)
        i120, i240 = list(cells).index(120), list(cells).index(240)
        limit = 2 * y[i240] - y[i120]
        ax.plot([0, inv[i120]], [limit, y[i120]], "--", color=SEG_EME, lw=0.8, zorder=2)
        ax.plot(0, limit, marker, mfc="white", mec=SEG_EME, mew=0.9, ms=5, zorder=4, clip_on=False)
        i60 = list(cells).index(60)
        ax.annotate(name, (inv[i60], y[i60]), xytext=(6, 4), textcoords="offset points", ha="left", va="bottom",
                    fontsize=style.NOTE, color=INK2)
    ax.set_xlim(-1.5, 36)
    ax.set_xlabel("1/" + style.var("N") + " ($10^{-3}$)")
    ax.set_ylabel("Conversion at 1.55 µm (%)")
    ax.text(0.97, 0.97, style.var("N") + " = 480 ... 30 cells", transform=ax.transAxes, ha="right", va="top", fontsize=style.NOTE,
            color=INK2)


def peak_panels(ax_x, ax_h, d):
    for case, _, marker, name in CASES:
        steps, peaks = [], []
        for h in (20, 10):
            key = f"{case}_peak_{h}nm"
            if key in d.files:
                steps.append(h ** 2)
                peaks.append(d[key])
        seg = (np.array(steps), np.array(peaks))
        res = sorted(int(k[len(case) + 5:-5]) for k in d.files
                     if k.startswith(f"{case}_meep") and k.endswith("_peak") and k[len(case) + 5:-5].isdigit())
        meep = (np.array([(1000 / r) ** 2 for r in res]), np.array([d[f"{case}_meep{r}_peak"] for r in res]))
        for (x, p), color, lim_key in ((seg, SEG_EME, f"{case}_peak"), (meep, MEEP, f"{case}_meep_inf_peak")):
            if not x.size:
                continue
            limit = d[lim_key]
            for ax, k, scale in ((ax_x, 0, 1.0), (ax_h, 1, 100.0)):
                ax.plot(x, scale * p[:, k], marker, color=color, mfc=color, mec="white", mew=0.6, ms=5, ls="none",
                        zorder=3)
                ax.plot([0, x[-1], x[-2]], scale * np.array([limit[k], p[-1, k], p[-2, k]]), "--", color=color,
                        lw=0.8, zorder=2)
                ax.plot(0, scale * limit[k], marker, mfc="white", mec=color, mew=0.9, ms=5, zorder=4, clip_on=False)
    for ax in (ax_x, ax_h):
        ax.set_xlim(-120, 2700)
        ax.set_xlabel("Squared grid step (nm$^2$)")
    ax_x.set_ylabel("Peak wavelength (µm)")
    ax_h.set_ylabel("Peak conversion (%)")


def main():
    di = np.load(DATA / "interfaces.npz", allow_pickle=True)
    dt = np.load(DATA / "turn30.npz", allow_pickle=True)
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(style.TWO_COLUMN, 1.95), gridspec_kw=dict(wspace=0.42))
    cells_panel(ax_a, di)
    peak_panels(ax_b, ax_c, dt)
    handles = [plt.Line2D([], [], color=SEG_EME, marker="s", ms=5, mec="white", ls="none", label="EME"),
               plt.Line2D([], [], color=MEEP, marker="s", ms=5, mec="white", ls="none", label="FDTD"),
               plt.Line2D([], [], color=INK2, marker="s", ms=5, ls="none", mec="white", label="x-cut LN"),
               plt.Line2D([], [], color=INK2, marker="^", ms=5, ls="none", mec="white", label="control crystal"),
               plt.Line2D([], [], color=INK2, marker="o", mfc="white", ms=5, ls="--", lw=0.8,
                          label="extrapolated")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, handletextpad=0.3,
               columnspacing=1.4)
    for ax, letter in zip((ax_a, ax_b, ax_c), "abc"):
        style.panel_label(ax, letter)
    style.save(fig, "convergence")


if __name__ == "__main__":
    main()
