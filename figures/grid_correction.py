"""Meep's grid dispersion and its correction for the R = 100 um bend (data/bend100_constant.npz from
python -m analysis.bend100):

(a) the FDTD index error n_FDTD - n_exact of the straight guide at 30 px/um against its heading on the grid (Bloch
    cells against MPB): TE0 at 1.55 um with the cos-series fit, the fits at 1.50 and 1.60 um, and TM0;
(b) the phase this error accumulates along the bend at 1.55 um, which is subtracted from Meep's S21.

    python -m figures.grid_correction      ->  figures/out/grid_correction.pdf
"""
import numpy as np

from analysis.common import DATA
from tfln_bend.geometry import clothoid_length

from . import style
from .style import INK2, MEEP, SHADE, plt


def main():
    d = np.load(DATA / "bend100_constant.npz", allow_pickle=True)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(style.ONE_COLUMN, 1.95), gridspec_kw=dict(wspace=0.55))

    theta, wl, dn, tm = d["grid_theta_deg"], d["grid_wl"], d["grid_dn"], d["grid_is_tm"].astype(bool)
    fit_theta = d["grid_fit_theta_deg"]
    for w, lw, alpha in ((1500, 0.7, 0.6), (1600, 0.7, 0.6), (1550, 1.4, 1.0)):
        y = 1e3 * d[f"grid_fit_dn_{w}"]
        ax_a.plot(fit_theta, y, "-", color=MEEP, lw=lw, alpha=alpha, zorder=2)
    # The Bloch cells run near 1.55 um (each at the FDTD's own wavelength, within 6 nm of the target).
    near = np.abs(wl - 1.55) < 0.01
    ax_a.plot(theta[near & ~tm], 1e3 * dn[near & ~tm], "s", color=MEEP, mfc=MEEP, mec="white", mew=0.6, ms=5,
              label="TE$_0$", zorder=3)
    ax_a.plot(theta[near & tm], 1e3 * dn[near & tm], "^", color=MEEP, mfc="white", mec=MEEP, mew=0.9, ms=5,
              label="TM$_0$", zorder=3)
    ax_a.set_xlim(-6, 96)
    ax_a.set_xticks([0, 45, 90])
    ax_a.set_xlabel("Heading " + style.var(r"\theta") + " (deg)")
    ax_a.set_ylabel(r"$\mathit{n}_\mathrm{FDTD} - \mathit{n}_\mathrm{exact}$ ($10^{-3}$)")
    ax_a.legend(loc="upper center", ncol=2, handletextpad=0.1, columnspacing=0.8)
    ax_a.set_ylim(2.0, 7.2)
    ax_a.set_yticks([2, 3, 4, 5, 6])
    style.panel_label(ax_a, "a")

    s, phase = d["grid_s"], d["grid_cumulative_1550"]
    ramp = clothoid_length(100.0)
    ax_b.axvspan(0, ramp, color=SHADE, lw=0, zorder=0)
    ax_b.text(ramp / 2, 0.96, "ramp", transform=ax_b.get_xaxis_transform(), ha="center", va="top", fontsize=style.NOTE,
              color=INK2)
    ax_b.text((ramp + s[-1]) / 2, 0.96, "arc", transform=ax_b.get_xaxis_transform(), ha="center", va="top",
              fontsize=style.NOTE, color=INK2)
    ax_b.plot(s, phase, "-", color=MEEP, lw=1.6)
    ax_b.annotate(f"{phase[-1]:.2f} rad", (s[-1], phase[-1]), xytext=(-12, 0), textcoords="offset points", ha="right",
                  va="center", fontsize=style.NOTE, color=INK2)
    ax_b.set_xlim(0, s[-1])
    ax_b.set_xticks([0, 50, 100, 150])
    ax_b.set_ylim(0, 1.25 * phase[-1])
    ax_b.set_xlabel("Path length " + style.var("s") + " (µm)")
    ax_b.set_ylabel("Phase error (rad)")
    style.panel_label(ax_b, "b")
    style.save(fig, "grid_correction")


if __name__ == "__main__":
    main()
