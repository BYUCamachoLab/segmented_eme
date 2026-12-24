"""seg_eme's cross-sections against MPB (Fig. 5; data/mpb_validation.npz from python -m analysis.mpb_validation):

(a) the straight ridge's TE0 and TM0 index, full x-cut tensor, seg_eme (extrapolated in mesh) minus MPB (mean of
    112/128/160 px/um) against heading; markers at 1.55 um with MPB's half-range as error bars, thin lines at 1.50
    and 1.60 um;
(b) the index change of the diagonal model (the full tensor without eps_su), seg_eme against MPB at 64 px/um;
(c) the R = 100 um curvature shift (bent minus straight), seg_eme against MPB at 64 px/um, the error bar spanning
    MPB at 48 px/um.

    python -m figures.mpb_validation      ->  figures/out/mpb_validation.pdf
"""
import numpy as np

from analysis.common import DATA

from . import style
from .style import INK2, SEG_EME, plt

BANDS = (("te0", "s", "TE$_0$"), ("tm0", "^", "TM$_0$"))


def heading_axis(ax):
    ax.set_xlim(-6, 96)
    ax.set_xticks([0, 22.5, 45, 67.5, 90])
    ax.set_xticklabels(["0", "22.5", "45", "67.5", "90"])
    ax.set_xlabel("Heading " + style.var(r"\theta") + " (deg)")


def main():
    d = np.load(DATA / "mpb_validation.npz", allow_pickle=True)
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(style.TWO_COLUMN, 1.95), gridspec_kw=dict(wspace=0.52))

    h, wls = d["headings"], d["wavelengths"]
    mid = int(np.argmin(np.abs(wls - 1.55)))
    # MPB's own spread over 112/128/160 px/um (half-range, largest over headings at 1.55 um), as bands about zero.
    spread = {band: 1e5 * np.nanmax(d[f"mpb_{band}_spread"][mid]) for band, _, _ in BANDS}
    ax_a.axhspan(-spread["tm0"], spread["tm0"], color="#f2f2f2", lw=0, zorder=0)
    ax_a.axhspan(-spread["te0"], spread["te0"], color="#e4e4e4", lw=0, zorder=0)
    for y, name in ((-spread["te0"] / 2, "TE$_0$"), (-(spread["te0"] + spread["tm0"]) / 2, "TM$_0$")):
        ax_a.text(45, y, f"MPB variation, {name}", ha="center", va="center", fontsize=style.NOTE, color=INK2)
    ax_a.axhline(0, color=INK2, lw=0.6, zorder=1)
    for band, marker, name in BANDS:
        diff = 1e5 * (d[f"seg_{band}"] - d[f"mpb_{band}"])
        for k, wl in enumerate(wls):
            if k != mid:
                ax_a.plot(h, diff[k], "-", color=SEG_EME, lw=0.6, alpha=0.5, zorder=2)
        ax_a.plot(h, diff[mid], marker, color=SEG_EME, mfc=SEG_EME, mec="white", mew=0.6, ms=5, ls="none", zorder=3)
        ax_a.annotate(name, (h[-1], diff[mid][-1]), xytext=(6, 0), textcoords="offset points", ha="left",
                      va="center", fontsize=style.NOTE, color=INK2)
    ax_a.set_ylim(-2.5, 3.6)
    ax_a.set_ylabel(r"$\mathit{n}_\mathrm{EME} - \mathit{n}_\mathrm{MPB}$ ($10^{-5}$)")
    heading_axis(ax_a)

    hm = d["model_headings"]
    for band, marker, name in BANDS:
        ax_b.plot(hm, 1e4 * d[f"diag_mpb_{band}"], "--", color=INK2, lw=1.0, zorder=2,
                  label="MPB" if band == "te0" else None)
        y = 1e4 * d[f"diag_seg_{band}"]
        ax_b.plot(hm, y, marker, color=SEG_EME, mfc=SEG_EME, mec="white", mew=0.6, ms=5, ls="none", zorder=3,
                  label="EME" if band == "te0" else None)
        # TE0 named at its minimum, TM0 at 15 degrees, where the curves are apart.
        k = int(np.argmin(y)) if band == "te0" else int(np.argmin(np.abs(hm - 15)))
        ax_b.annotate(name, (hm[k], y[k]), xytext=(-7, -3) if band == "te0" else (5, 4), textcoords="offset points",
                      ha="right" if band == "te0" else "left", va="center" if band == "te0" else "bottom",
                      fontsize=style.NOTE, color=INK2)
    ax_b.set_ylabel(r"$\mathit{n}_\mathrm{diagonal} - \mathit{n}_\mathrm{full}$ ($10^{-4}$)")
    ax_b.set_ylim(-4.0, 0.5)
    ax_b.legend(loc="lower right", handletextpad=0.4)
    heading_axis(ax_b)

    hb = d["bent_headings"]
    res = list(d["mpb_bent_resolutions"])
    i64, i48 = res.index(64), res.index(48)
    for band, marker, name in BANDS:
        k = 0 if band == "te0" else 1
        seg = 1e4 * d["curv_full_seg"][k]
        mpb = 1e4 * d["curv_full_mpb"][k]
        lo, hi = np.minimum(mpb[i48], mpb[i64]), np.maximum(mpb[i48], mpb[i64])
        ax_c.errorbar(hb + 2.5, mpb[i64], yerr=[mpb[i64] - lo, hi - mpb[i64]], fmt=marker, mfc="white", mec=INK2,
                      mew=0.9, ms=4.5, ecolor=INK2, elinewidth=0.6, capsize=0, zorder=2,
                      label="MPB" if band == "te0" else None)
        ax_c.plot(hb - 2.5, seg, marker, color=SEG_EME, mfc=SEG_EME, mec="white", mew=0.6, ms=5, ls="none", zorder=3,
                  label="EME" if band == "te0" else None)
        ax_c.annotate(name, (hb[-1] + 2.5, mpb[i64][-1]), xytext=(6, 0), textcoords="offset points", ha="left",
                      va="center", fontsize=style.NOTE, color=INK2)
    ax_c.set_ylabel("Curvature shift ($10^{-4}$)")
    ax_c.set_ylim(2.0, 5.9)
    ax_c.set_yticks([2, 3, 4, 5])
    ax_c.legend(loc="upper center", ncol=2, handletextpad=0.3, columnspacing=1.0)
    heading_axis(ax_c)

    for ax, letter in zip((ax_a, ax_b, ax_c), "abc"):
        style.panel_label(ax, letter)
    style.save(fig, "mpb_validation")


if __name__ == "__main__":
    main()
