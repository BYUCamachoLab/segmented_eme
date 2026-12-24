"""Refractive indices of the films: congruent lithium niobate and fused silica, from their published Sellmeier
equations, plus the Lorentzian band fits that the FDTD references use.

- LN (ordinary 'ln_o', extraordinary 'ln_e'): Zelmon, Small and Jundt, J. Opt. Soc. Am. B 14, 3319 (1997), congruent
  LN. At 1.55 um: n_o = 2.21111, n_e = 2.13756.
- Buried oxide ('box') and cladding ('cvd'): fused silica, Malitson, J. Opt. Soc. Am. 55, 1205 (1965). At 1.55 um:
  1.44402. Both oxides use the same data, so the film sits in a uniform oxide.

Wavelengths are vacuum wavelengths in um. Three ways to use the data:
- constant_indices(wl): the indices at one wavelength (1.55 um for the constant-index validation);
- index_models('table'): the Sellmeier equations themselves, evaluated at each wavelength (dispersive runs);
- index_models('fit', band): a Lorentzian fit over a band, eps = eps_inf + sum_k sigma_k wl^2 / (wl^2 - pole_k^2), the
  form Meep can time-step (band_fit). Comparing the EME with dispersive FDTD on this fit compares like with like.
"""
import functools
import itertools
import warnings

import numpy as np

FILMS = ("ln_o", "ln_e", "box", "cvd")

# Sellmeier terms (A_k, B_k in um^2) of n^2 - 1 = sum_k A_k wl^2 / (wl^2 - B_k).
ZELMON_LN = {
    "ln_o": ((2.6734, 0.01764), (1.2290, 0.05914), (12.614, 474.6)),
    "ln_e": ((2.9804, 0.02047), (0.5981, 0.0666), (8.9543, 416.08)),
}
MALITSON_SIO2 = ((0.6961663, 0.0684043**2), (0.4079426, 0.1162414**2), (0.8974794, 9.896161**2))
SELLMEIER = {"ln_o": ZELMON_LN["ln_o"], "ln_e": ZELMON_LN["ln_e"], "box": MALITSON_SIO2, "cvd": MALITSON_SIO2}


def sellmeier_index(film: str, wl):
    """Index of a film at wavelength(s) wl (um)."""
    wl2 = np.asarray(wl, dtype=float) ** 2
    return np.sqrt(1 + sum(a * wl2 / (wl2 - b) for a, b in SELLMEIER[film]))


def constant_indices(wl: float = 1.55) -> dict:
    """{film: index} at one wavelength, for constant-index runs."""
    return {film: float(sellmeier_index(film, wl)) for film in FILMS}


def ln_xcut(indices: dict) -> tuple:
    """LN (n_x, n_y, n_z) in the chip frame for x-cut LN, extraordinary axis along chip y."""
    return (indices["ln_o"], indices["ln_e"], indices["ln_o"])


def band_fit(wl_min: float = 1.5, wl_max: float = 1.6, tol: float = 1e-5) -> dict:
    """Lorentzian fits of the films' permittivities over [0.95 wl_min, 1.05 wl_max].

    Each film is fitted as eps(wl) = eps_inf + sigma_uv wl^2 / (wl^2 - p_uv^2) + sigma_ir wl^2 / (wl^2 - p_ir^2), which
    is Meep's lossless LorentzianSusceptibility with frequency 1 / p_k. All films share the two poles, so an FDTD cell
    needs two polarization fields however many films it holds. Meep's subpixel smoothing treats eps_inf and the poles
    differently, so of the pole pairs that reproduce every film within tol in n, the one with the largest LN eps_inf is
    kept: eps_inf then carries ~98 % of LN's eps - 1 in the telecom band. The UV pole stays between 0.1 um (Meep's time
    stepping is stable down to ~16 px/um) and half the shortest wavelength; the IR pole only supplies the -D wl^2 term.

    Returns {'range': (lo, hi), 'poles': (p_uv, p_ir) in um, film: (eps_inf, sigma_uv, sigma_ir, max |n_fit - n|)}.
    """
    return _band_fit(float(wl_min), float(wl_max), float(tol))


@functools.lru_cache(maxsize=None)
def _band_fit(wl_min, wl_max, tol):
    import scipy.optimize
    lo, hi = 0.95 * wl_min, 1.05 * wl_max
    wl = np.arange(0.5, 2.0 + 1e-9, 0.0005)        # the Sellmeier curves sampled every 0.5 nm
    inside = (wl >= lo) & (wl <= hi)
    tables = {film: (wl[inside], sellmeier_index(film, wl)[inside]) for film in FILMS}

    def fit(w, n, poles):
        # Linear in (eps_inf - 1, sigma_uv, sigma_ir) once the poles are fixed; all three kept >= 0. Rows are weighted
        # by 1/(2n), so the residual is roughly the error in n.
        columns = np.column_stack([np.ones_like(w)] + [w**2 / (w**2 - p**2) for p in poles])
        weights = 1 / (2 * n)
        x, _ = scipy.optimize.nnls(columns * weights[:, None], (n**2 - 1) * weights)
        return 1 + x[0], x[1], x[2], np.max(np.abs(np.sqrt(1 + columns @ x) - n))

    candidates = []
    for poles in itertools.product(np.linspace(0.1, 0.5 * wl_min, 81), np.linspace(max(4.0, 3 * wl_max), 60, 29)):
        films = {name: fit(w, n, poles) for name, (w, n) in tables.items()}
        candidates.append((max(f[3] for f in films.values()), poles, films))
    within = [c for c in candidates if c[0] <= tol]
    if not within:
        best = min(candidates, key=lambda c: c[0])
        warnings.warn(f"No Lorentzian fit over {lo:.3f}-{hi:.3f} um is within {tol:.1e} in n; "
                      f"using the best one, {best[0]:.1e}.")
        within = [best]
    _, poles, films = max(within, key=lambda c: min(c[2]["ln_o"][0], c[2]["ln_e"][0]))
    return {"range": (lo, hi), "poles": tuple(float(p) for p in poles),
            **{name: tuple(float(v) for v in f) for name, f in films.items()}}


@functools.lru_cache(maxsize=None)
def index_models(materials: str, band=(1.5, 1.6)) -> dict:
    """{film: function wavelength (um) -> index} for materials 'table' (the Sellmeier equations) or 'fit' (the
    Lorentzian band fit for `band`)."""
    from segmented_eme.dispersion import Lorentzian, Sellmeier
    if materials == "table":
        return {film: Sellmeier(SELLMEIER[film]) for film in FILMS}
    if materials == "fit":
        fit = band_fit(*band)
        return {film: Lorentzian(fit[film][0], fit["poles"], fit[film][1:3]).index for film in FILMS}
    raise ValueError(f"materials must be 'table' or 'fit' here, not {materials!r}")
