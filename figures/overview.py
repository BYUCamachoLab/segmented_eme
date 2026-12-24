"""The device and its EME cells (Fig. 1), from the geometry code alone (src/tfln_bend):

(a) the simulated 90 degree half of the R = 100 um racetrack bend, seen from above, cut into equal EME cells (24 here
    for legibility; the paper's runs use 120 and 240), with the local frame (s, u) and the x-cut crystal's c axis at
    one cell; the guide's width is drawn to scale x4. Inset: the whole racetrack, the simulated quarter in blue;
(b) curvature and heading along the path, exact and as the cells' piecewise-constant values;
(c) the cross-section (to scale) with the local frame.

    python -m figures.overview      ->  figures/out/overview.pdf
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

from tfln_bend import cells as tc
from tfln_bend.geometry import bend_cells, centreline, clothoid_length, curvature, heading, path_length

from . import style
from .style import AXIS, INK, INK2, SEG_EME, SHADE, plt

RADIUS = 100.0
CELLS_SHOWN = 24
WIDTH_SCALE = 4.0
CELL_TINTS = ("#cfe3fa", "#8dbbef")     # the seg_eme blue, light and mid
C_AXIS = "#8a5a00"                      # the crystal axis: a dark ochre, not one of the series colours


def band(s0, s1, half_width, n=12):
    """Polygon of the guide between arc lengths s0 and s1."""
    s = np.linspace(s0, s1, n)
    c = centreline(s, RADIUS)
    th = heading(s, RADIUS)
    normal = np.column_stack([-np.sin(th), np.cos(th)])
    return np.vstack([c + half_width * normal, (c - half_width * normal)[::-1]])


def arrow(ax, start, end, color, label=None, offset=(0, 0), **kw):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=color, zorder=5))
    if label:
        ax.annotate(label, end, xytext=offset, textcoords="offset points", ha="center", va="center", fontsize=style.NOTE,
                    color=color, **kw)


def racetrack(radius, straight):
    """Centreline of the whole racetrack: straight, 180 degree turn, straight, turn; and the simulated quarter."""
    s = np.linspace(0, path_length(radius), 200)
    quarter = centreline(s, radius)
    p = quarter[-1]
    turn = np.vstack([quarter, np.column_stack([quarter[::-1, 0], 2 * p[1] - quarter[::-1, 1]])])
    other = np.column_stack([-straight - turn[:, 0], 2 * p[1] - turn[:, 1]])
    loop = np.vstack([turn, other, turn[:1]])
    return loop, quarter


def plan_view(ax):
    lb = path_length(RADIUS)
    half = WIDTH_SCALE * tc.TOP_WIDTH / 2
    for k, cell in enumerate(bend_cells(RADIUS, CELLS_SHOWN)):
        ax.add_patch(Polygon(band(cell.s_start, cell.s_end, half), closed=True, fc=CELL_TINTS[k % 2], ec="white",
                             lw=0.4, zorder=2))
    s = np.linspace(0, lb, 400)
    c = centreline(s, RADIUS)
    ax.plot(c[:, 0], c[:, 1], color=SEG_EME, lw=0.6, zorder=3)
    # Where the clothoid ramp ends.
    lc = clothoid_length(RADIUS)
    end = band(lc, lc, 2.2 * half, n=1)
    ax.plot(end[:, 0], end[:, 1], color=INK2, lw=0.8, zorder=4)
    ax.annotate("ramp ends", end[0], xytext=(-3, 3), textcoords="offset points", ha="right", va="bottom",
                fontsize=style.NOTE, color=INK2)
    # Local frame and c axis at the cell nearest 45 degrees.
    s45 = lc + RADIUS * (np.pi / 4 - np.pi / 8)
    p = centreline(s45, RADIUS)[0]
    th = float(heading(s45, RADIUS))
    t, u = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    length = 24.0
    arrow(ax, p, p + length * t, INK, style.var("s"), offset=(5, -3))
    arrow(ax, p, p + length * u, INK, style.var("u"), offset=(-4, 4))
    arrow(ax, p, p + np.array([0, length]), C_AXIS, style.var("c"), offset=(5, 3))
    ax.text(126, 17, style.var(r"\theta") + " = 45°", ha="center", va="center", fontsize=style.NOTE, color=INK2)
    ax.set_aspect("equal")
    ax.set_xlim(-6, 150)
    ax.set_ylim(-12, 112)
    ax.set_xlabel(style.var("x") + " (µm)")
    ax.set_ylabel(style.var("y") + " (µm)")
    # Inset: the racetrack.
    inset = ax.inset_axes([0.02, 0.60, 0.42, 0.38])
    loop, quarter = racetrack(RADIUS, 150.0)
    inset.plot(loop[:, 0], loop[:, 1], color=AXIS, lw=1.0)
    inset.plot(quarter[:, 0], quarter[:, 1], color=SEG_EME, lw=2.0, solid_capstyle="butt")
    inset.set_aspect("equal")
    inset.axis("off")


def profile_panels(ax_k, ax_t):
    lb = path_length(RADIUS)
    lc = clothoid_length(RADIUS)
    s = np.linspace(0, lb, 600)
    cells = bend_cells(RADIUS, CELLS_SHOWN)
    edges = np.array([c.s_start for c in cells] + [cells[-1].s_end])
    for ax in (ax_k, ax_t):
        ax.axvspan(0, lc, color=SHADE, lw=0, zorder=0)
        ax.set_xlim(0, lb)
    ax_k.plot(s, 1e3 * curvature(s, RADIUS), color=INK, lw=1.2, zorder=3, label="exact")
    ax_k.stairs(1e3 * np.array([c.curvature for c in cells]), edges, baseline=None, color=SEG_EME, lw=1.0, zorder=4,
                label="cells")
    ax_k.set_ylabel("Curvature\n(1/mm)")
    ax_k.set_ylim(0, 12.5)
    ax_k.tick_params(labelbottom=False)
    ax_k.text(lc / 2, 0.93, "ramp", transform=ax_k.get_xaxis_transform(), ha="center", va="top", fontsize=style.NOTE,
              color=INK2)
    ax_k.text((lc + lb) / 2, 0.93, "arc", transform=ax_k.get_xaxis_transform(), ha="center", va="top", fontsize=style.NOTE,
              color=INK2)
    ax_k.legend(loc="lower right", handlelength=1.4, borderaxespad=0.2)
    ax_t.plot(s, np.degrees(heading(s, RADIUS)), color=INK, lw=1.2, zorder=3)
    ax_t.stairs(np.degrees([c.heading for c in cells]), edges, baseline=None, color=SEG_EME, lw=1.0, zorder=4)
    ax_t.set_ylabel("Heading " + style.var(r"\theta") + "\n(deg)")
    ax_t.set_ylim(0, 95)
    ax_t.set_yticks([0, 45, 90])
    ax_t.set_yticklabels(["0", "45", "90"])
    ax_t.set_xlabel("Path length " + style.var("s") + " (µm)")


def cross_section(ax):
    w_top, w_base = tc.TOP_WIDTH, tc.BASE_WIDTH
    etch, slab = tc.ETCH_DEPTH, tc.SLAB_THICKNESS
    x0, x1, y0, y1 = -1.9, 2.3, -1.0, 1.3
    ax.add_patch(Rectangle((x0, y0), x1 - x0, -slab - y0, fc=SHADE, ec="none", zorder=1))
    ln_color = "#c9c9c9"
    ax.add_patch(Rectangle((x0, -slab), x1 - x0, slab, fc=ln_color, ec="none", zorder=2))
    ax.add_patch(Polygon([(-w_base / 2, 0), (w_base / 2, 0), (w_top / 2, etch), (-w_top / 2, etch)], closed=True,
                         fc=ln_color, ec="none", zorder=2))
    ax.text(x0 + 0.08, -slab / 2, "LN film (x-cut)", ha="left", va="center", fontsize=style.NOTE, color=INK)
    ax.text(x0 + 0.08, -slab - 0.15, "SiO$_2$", ha="left", va="center", fontsize=style.NOTE, color=INK2)
    ax.text(x0 + 0.08, y1 - 0.2, "SiO$_2$", ha="left", va="center", fontsize=style.NOTE, color=INK2)
    # Dimensions.
    dim = dict(arrowstyle="<->", lw=0.6, color=INK2, shrinkA=0, shrinkB=0, mutation_scale=5)
    ax.annotate("", (-w_top / 2, etch + 0.1), (w_top / 2, etch + 0.1), arrowprops=dim)
    ax.text(0, etch + 0.13, f"{w_top:g} µm", ha="center", va="bottom", fontsize=style.NOTE, color=INK2)
    xr = w_base / 2 + 0.25
    ax.annotate("", (xr, 0), (xr, etch), arrowprops=dim)
    ax.text(xr + 0.05, etch / 2, f"{etch:g} µm", ha="left", va="center", fontsize=style.NOTE, color=INK2)
    ax.annotate("", (xr, -slab), (xr, 0), arrowprops=dim)
    ax.text(xr + 0.05, -slab / 2, f"{slab:g} µm", ha="left", va="center", fontsize=style.NOTE, color=INK2)
    ax.text(-w_base / 2 - 0.02, 0.04, f"{tc.SIDEWALL_ANGLE:g}°", ha="right", va="bottom", fontsize=style.NOTE, color=INK2)
    # Local frame: u (the axis) towards the centre of curvature, v up, s out of the page.
    o = np.array([x1 - 0.2, y0 + 0.2])
    ax.plot(*o, "o", ms=6, mfc="white", mec=INK, mew=0.8, zorder=6)
    ax.plot(*o, "o", ms=1.5, color=INK, zorder=7)
    ax.annotate(style.var("s") + " (out of the page)", o, xytext=(-7, 0), textcoords="offset points", ha="right", va="center",
                fontsize=style.NOTE, color=INK)
    ax.text(x1 - 0.05, y1 - 0.36, style.var("c") + " axis in plane,\nat " + style.var(r"\theta") + " from " + style.var("u"), ha="right", va="center", fontsize=style.NOTE,
            color=C_AXIS)
    ax.set_aspect("equal")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_yticks([-1, 0, 1])
    ax.set_xlabel(style.var("u") + " (µm)")
    ax.set_ylabel(style.var("v") + " (µm)")
    ax.grid(False)


def main():
    fig = plt.figure(figsize=(style.TWO_COLUMN, 2.1))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1.0, 1.15], wspace=0.55, hspace=0.12)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_k = fig.add_subplot(gs[0, 1])
    ax_t = fig.add_subplot(gs[1, 1], sharex=ax_k)
    ax_c = fig.add_subplot(gs[:, 2])
    plan_view(ax_a)
    profile_panels(ax_k, ax_t)
    cross_section(ax_c)
    for ax, letter in ((ax_a, "a"), (ax_k, "b"), (ax_c, "c")):
        style.panel_label(ax, letter)
    style.save(fig, "overview")


if __name__ == "__main__":
    main()
