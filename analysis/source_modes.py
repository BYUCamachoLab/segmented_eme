"""Effect of the FDTD source on the turns. Meep launches the mode profile of the source's centre frequency at all frequencies,
so away from the centre it also launches the other guided modes, which interfere with the light converted in the turn.

runs/meep/source_modes_<film>_centre<wl>_res<r>.npz (references/meep/source_modes.py) hold the launched amplitudes in a
straight guide; runs/meep/turn_R30_source1.60_res20.npz repeats the x-cut turn at 20 px/um with the source centred at 1.60 um.
- x-cut LN: the launched TM0 vanishes with the grid step. The change of the conversion per launched amplitude, measured at
  20 px/um, times the amplitude at each resolution's peak gives the error of each peak and of the extrapolated peak.
- biaxial film: the launched amplitudes hardly depend on the grid at long wavelengths and change by up to 35 % at short ones.
  The correction of analysis/biaxial_turn.py, measured at 20 px/um, is repeated with these factors to bound its error.

    python -m analysis.source_modes     ->  data/source_modes.npz      (after analysis.turn30 and analysis.biaxial_turn)
"""
import numpy as np

from .biaxial_turn import COLUMNS, fdtd_powers
from .common import DATA, RUNS, resolution_limit

CENTRE = 2 / (1 / 1.45 + 1 / 1.60)


def launched(film, resolution, centre="1.52"):
    """(wavelengths, |amplitude| of bands 1-3 relative to band 1) launched into the straight guide."""
    with np.load(RUNS / "meep" / f"source_modes_{film}_centre{centre}_res{resolution}.npz") as d:
        return d["wl"], np.abs(d["s21"])


def main():
    out = {}
    for film in ("xcut", "biaxial"):
        for res in (20, 30, 40):
            wl, amp = launched(film, res)
            out[f"{film}_{res}"] = amp
            print(f"{film} {res} px/um, launched power in bands 2, 3 (1e-6) at 1.50, 1.56, 1.60 um:",
                  *(np.round(1e6 * np.interp([1.50, 1.56, 1.60], wl, amp[k] ** 2), 2) for k in (1, 2)))
    out["wavelength_um"] = wl

    # x-cut LN: error of the conversion peak
    base_wl, base, base_centre = fdtd_powers(RUNS / "meep" / "turn_R30_res20.npz")
    far_wl, far, _ = fdtd_powers(RUNS / "meep" / "turn_R30_source1.60_res20.npz")
    grid = np.linspace(1.527, 1.60, 293)
    change = np.interp(grid, far_wl, far[:, 1]) - np.interp(grid, base_wl, base[:, 1])
    # The launched TM0 changes sign with the offset from the centre, so between the two centres the amplitudes add.
    step = sum(np.interp(grid, w, amp[1]) for w, amp in (launched("xcut", 20), launched("xcut", 20, "1.60")))
    with np.load(DATA / "turn30.npz", allow_pickle=True) as t:
        peaks = {r: t[f"xcut_meep{r}_peak"] for r in (20, 30, 40)}
        limit_peak, eme_peak = t["xcut_meep_inf_peak"], t["xcut_peak"]
    sensitivity = np.interp(peaks[20][0], grid, change / step)
    error = {r: sensitivity * np.interp(p[0], launched("xcut", r)[0], launched("xcut", r)[1][1]) for r, p in peaks.items()}
    limits = [resolution_limit(error[a], error[b], a, b) for a, b in ((30, 40), (20, 30))]
    print("x-cut LN, change of the conversion peak by the source (percentage points): at 20, 30, 40 px/um",
          *(f"{100 * error[r]:.3f}" for r in error), f"| extrapolated from 30/40: {100 * limits[0]:+.3f}, from 20/30: "
          f"{100 * limits[1]:+.3f}")
    print(f"  FDTD - EME at the peak: {100 * (limit_peak[1] - eme_peak[1]):.3f} percentage points, "
          f"with the 30/40 value {100 * (limit_peak[1] + limits[0] - eme_peak[1]):.3f}")
    out.update(xcut_peak_error=np.array([error[r] for r in (20, 30, 40)]), xcut_peak_error_limit=np.array(limits))

    # biaxial film: the correction with the launched amplitudes of the resolution limit instead of 20 px/um
    with np.load(DATA / "biaxial_turn.npz", allow_pickle=True) as b:
        bwl, eme, limit, shift = (b[k] for k in ("wavelength_um", "eme", "fdtd_limit", "fdtd_source_shift"))
    far_from_centre = np.abs(bwl - CENTRE) > 0.03      # nearer, the amplitudes are too small for a ratio
    for band in (2, 3):
        a = {r: np.interp(bwl, launched("biaxial", r)[0], launched("biaxial", r)[1][band - 1]) for r in (20, 30, 40)}
        factor = np.where(far_from_centre, resolution_limit(a[30], a[40], 30, 40) / a[20], 1.0)
        diff = eme - limit - shift * factor[:, None]
        out[f"biaxial_diff_scaled_band{band}"] = diff
        print(f"biaxial, correction scaled as band {band} (factor {factor.min():.2f} to {factor.max():.2f}): largest "
              "EME - FDTD (1e-3)", *(f"{c} {1e3 * np.abs(diff[:, k]).max():.3f}," for k, c in enumerate(COLUMNS)))
    np.savez(DATA / "source_modes.npz", **out)
    print(f"saved {DATA / 'source_modes.npz'}")


if __name__ == "__main__":
    main()
