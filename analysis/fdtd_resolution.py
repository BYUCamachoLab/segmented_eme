"""The FDTD results of the constant-index structures as functions of the resolution, against the EME results:

1. the power of the R = 100 um bend, from 10, 20 and 30 px/um: the TE0 loss at each resolution and extrapolated from 20
   and 30 px/um, and, at 10 and 20 px/um (the 30 px/um run recorded TE0 only), the conversion to TM0, the sum of the
   three output modes and the net power through the two port planes;
2. the TE0 phase of the bend (10, 20, 30 px/um) and of the R = 30 um turn (20, 30, 40 px/um), extrapolated with error
   terms proportional to 1/r^2 and 1/r^4. This is independent of the grid correction in analysis/reference_phase.py: it
   uses neither MPB's indices nor the straight guides.

Extrapolating the power. The grid lowers the TE0-TM0 index gap, which moves the conversion to longer wavelengths (the
turn's peak by 28 nm at 20 px/um), so the loss at a fixed wavelength is not proportional to 1/r^2. Its extrapolation
is given for three quantities that are each taken as linear in 1/r^2: the loss, its square root and its logarithm. Their
spread shows how far the extrapolated loss can be trusted.

Extrapolating the phase. With errors of 3-30 rad the 1/r^4 term matters. What the next term leaves is estimated from the
dispersion relation of a plane wave with the guide's index on the Yee grid (Courant number 0.5), averaged over the
headings of the path. In the turn, the output guide runs opposite to the input guide, so the output mode's fields in the
lab frame, and with them Meep's S21, change sign (pi is subtracted).

    python -m analysis.fdtd_resolution     ->  data/fdtd_resolution.npz
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from tfln_bend.geometry import bend_length, heading

from .common import (DATA, RUNS, cells_limit, column, mesh_limit, resolution_limit, seg_eme_files, seg_eme_spectrum)

BAND = (1.50, 1.60)
GUIDE_INDEX = 1.96                      # TE0, for the plane-wave estimate only
TURNS = {"xcut": ("turn30_constant_full", "turn_R30"), "dispersive": ("turn30_fit_full", "turn_R30_dispersive")}
RULES = {"loss": (lambda p: p, lambda y: y), "square root": (np.sqrt, np.square), "logarithm": (np.log, np.exp)}


def polynomial_limit(values):
    """Resolution -> infinity of {resolution: value} by the polynomial in 1/r^2 through all of them."""
    x = {r: 1 / r ** 2 for r in values}
    return sum(np.asarray(v) * np.prod([x[s] / (x[s] - x[r]) for s in values if s != r]) for r, v in values.items())


def whole_turns(difference, resolutions, k0_length):
    """Phase differences FDTD - EME {resolution: array}, each moved by multiples of 2 pi to the one nearest to the
    plane-wave estimate at its middle wavelength."""
    out = {}
    for r in resolutions:
        d, i = difference[r], difference[r].size // 2
        out[r] = d - 2 * np.pi * np.round((d[i] - k0_length[r]) / (2 * np.pi))
    return out


def yee_phase_error(resolution, length, headings, wavelength=1.55, courant=0.5):
    """Phase error (rad) over `length` of a plane wave of index GUIDE_INDEX on the Yee grid, averaged over headings."""
    step, omega = 1 / resolution, 2 * np.pi / wavelength
    dt = courant * step
    rhs = (GUIDE_INDEX * np.sin(omega * dt / 2) / dt) ** 2

    def k_numerical(theta):
        def f(k):
            return sum((np.sin(k * t * step / 2) / step) ** 2 for t in (np.cos(theta), np.sin(theta))) - rhs
        return brentq(f, 0.5 * GUIDE_INDEX * omega, 1.5 * GUIDE_INDEX * omega, xtol=1e-14, rtol=1e-14)
    return length * (np.mean([k_numerical(t) for t in headings]) - GUIDE_INDEX * omega)


def report_phase(name, wl, difference, resolutions, length, headings):
    """Extrapolated FDTD - EME phase of one structure. Returns {pair or triple of resolutions: array}."""
    estimate = {r: yee_phase_error(r, length, headings) for r in resolutions}
    difference = whole_turns(difference, resolutions, estimate)
    sets = [resolutions[-2:], resolutions] if len(resolutions) > 2 else [resolutions]
    out = {}
    show = [int(np.argmin(np.abs(wl - w))) for w in (1.50, 1.525, 1.55, 1.575, 1.60)]
    print(f"\n{name}: TE0 phase, FDTD - EME (rad), at {wl[show].round(3)} um")
    for r in resolutions:
        print(f"  {r} px/um: {difference[r][show].round(3)}   (plane wave at 1.55 um: {estimate[r]:.3f})")
    for rs in sets:
        out[rs] = polynomial_limit({r: difference[r] for r in rs})
        left = polynomial_limit({r: estimate[r] for r in rs})
        print(f"  limit from {rs}: {out[rs][show].round(4)}, largest {np.abs(out[rs]).max():.4f}; left over for the plane "
              f"wave {left:+.4f}")
    return difference, out


def bend_power(eme, meep, wl):
    """Print and collect the bend's powers on the EME wavelengths."""
    def on_wl(d, y):
        return CubicSpline(d["wavelengths"], y)(wl)

    loss_eme = 1 - eme["te0"]
    loss = {r: on_wl(d, 1 - np.abs(d["s21"]) ** 2) for r, d in meep.items()}
    limits = {name: back(resolution_limit(f(loss[20]), f(loss[30]), 20, 30)) for name, (f, back) in RULES.items()}
    print("R = 100 um bend: TE0 loss (1e-3)")
    print(f"{'wl':>6} {'EME':>7} | " + " ".join(f"{r:>7}" for r in loss) + "  px/um | 20/30 -> inf, linear in the " +
          ", ".join(RULES) + " | minus EME")
    for i, w in enumerate(wl):
        print(f"{w:6.3f} {1e3 * loss_eme[i]:7.3f} | " + " ".join(f"{1e3 * v[i]:7.3f}" for v in loss.values()) + "        | " +
              " ".join(f"{1e3 * v[i]:7.3f}" for v in limits.values()) + " | " +
              " ".join(f"{1e3 * (v[i] - loss_eme[i]):+6.3f}" for v in limits.values()))
    out = dict(bend_loss_eme=loss_eme, bend_tm0_eme=eme["tm0"], **{f"bend_loss_{r}": v for r, v in loss.items()},
               **{f"bend_loss_limit_{name.replace(' ', '_')}": v for name, v in limits.items()})

    tm0_eme = CubicSpline(wl, np.log(eme["tm0"]))
    for r in (20, 10):
        d = meep[r]
        bands = np.abs(d["s21_bands"]) ** 2
        tm0 = on_wl(d, bands[1])
        lost = 1 - bands.sum(axis=0)
        flux = 1 - d["flux_o2"] / d["flux_o1"]
        # The shift that maps EME's falling TM0 spectrum onto FDTD's, where it stays inside EME's band.
        shift = np.full_like(wl, np.nan)
        for i, w in enumerate(wl):
            f = lambda s: tm0_eme(w - s) - np.log(tm0[i])  # noqa: E731
            if f(0) < 0 < f(w - wl[0]):
                shift[i] = brentq(f, 0, w - wl[0])
        print(f"\n{r} px/um: TM0 {1e3 * tm0[[0, wl.size // 2, -1]].round(5)}e-3 at the band's ends and middle, EME "
              f"{1e3 * eme['tm0'][[0, wl.size // 2, -1]].round(5)}e-3")
        print(f"  share of the TE0 loss's excess over EME that is TM0's excess: "
              f"{((tm0 - eme['tm0']) / (loss[r] - loss_eme))[[0, wl.size // 2, -1]].round(2)}")
        print(f"  EME's TM0 spectrum shifted by {np.nanmin(1e3 * shift):.1f} to {np.nanmax(1e3 * shift):.1f} nm gives "
              f"FDTD's ({np.isfinite(shift).sum()} wavelengths)")
        print(f"  1 - (TE0 + TM0 + TE1): {1e3 * lost.min():.2f} to {1e3 * lost.max():.2f}e-3; 1 - (net power through o2 / "
              f"through o1): {1e3 * flux.min():.2f} to {1e3 * flux.max():.2f}e-3")
        out.update({f"bend_tm0_{r}": tm0, f"bend_shift_{r}": shift, f"bend_in_no_mode_{r}": on_wl(d, lost),
                    f"bend_flux_deficit_{r}": on_wl(d, flux)})
    return out


def main():
    eme = np.load(DATA / "bend100_constant.npz", allow_pickle=True)
    wl = eme["wavelength_um"]
    meep = {r: np.load(RUNS / "meep" / f"bend_R100_res{r}.npz") for r in (10, 20, 30)}
    out = dict(wavelength_um=wl, **bend_power(eme, meep, wl))

    length = bend_length(100.0)
    difference = {r: CubicSpline(d["wavelengths"], np.unwrap(np.angle(d["s21"])))(wl) - eme["phase"]
                  for r, d in meep.items()}
    headings = heading(np.linspace(0, length, 91), 100.0)
    _, limit = report_phase("R = 100 um bend", wl, difference, (10, 20, 30), length, headings)
    out.update(bend_phase_10_20_30=limit[(10, 20, 30)], bend_phase_20_30=limit[(20, 30)])

    length = 2 * bend_length(30.0)
    half = heading(np.linspace(0, length / 2, 91), 30.0)
    for case, (family, name) in TURNS.items():
        sp = {(n, h): seg_eme_spectrum(seg_eme_files(family, n, h), "bidirectional")
              for n in (120, 240) for h in ("0.02", "0.01")}
        w = np.array([x for x in sorted(set.intersection(*map(set, sp.values()))) if BAND[0] <= x <= BAND[1]])
        phi = {h: cells_limit(column(sp[(120, h)], w, "phi"), column(sp[(240, h)], w, "phi")) for h in ("0.02", "0.01")}
        phi = mesh_limit(phi["0.02"], phi["0.01"])
        difference = {}
        for r in (20, 30, 40):
            with np.load(RUNS / "meep" / f"{name}_res{r}.npz", allow_pickle=True) as d:
                difference[r] = CubicSpline(d["wavelengths"], np.unwrap(np.angle(d["s21"][0])))(w) - np.pi - phi
        _, limit = report_phase(f"R = 30 um turn, {case}", w, difference, (20, 30, 40), length, half)
        out.update({f"turn_{case}_wl": w, f"turn_{case}_phase_20_30_40": limit[(20, 30, 40)],
                    f"turn_{case}_phase_30_40": limit[(30, 40)]})
    np.savez(DATA / "fdtd_resolution.npz", **out)
    print(f"\nsaved {DATA / 'fdtd_resolution.npz'}")


if __name__ == "__main__":
    main()
