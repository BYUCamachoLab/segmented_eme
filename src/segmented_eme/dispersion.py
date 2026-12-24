"""Wavelength-dependent indices and permittivities for geometry.DispersiveMaterial. Wavelengths are vacuum wavelengths
in um.

- TableFit: a least-squares polynomial in wavelength through a tabulated index (or permittivity) over a window. A
  smoothing fit, not an interpolating spline: index tables are typically rounded (to 1e-6, say), and a spline
  through rounded values puts that noise into dn/dlambda, i.e. ~1e-4 into the group index.
- Lorentzian: eps(lambda) = eps_inf + sum_k sigma_k lambda^2 / (lambda^2 - pole_k^2), Meep's lossless
  LorentzianSusceptibility with frequency 1 / pole_k (the band fits of tfln_bend.materials, used by the FDTD
  references).
- Sellmeier: n(lambda) from n^2 = 1 + sum_k A_k lambda^2 / (lambda^2 - B_k), B_k in um^2, the form in which published
  dispersion data (e.g. Zelmon et al. 1997 for LN, Malitson 1965 for fused silica) are given.
"""
from dataclasses import dataclass, field
from typing import Sequence, Tuple

import numpy as np


@dataclass
class TableFit:
    """Polynomial of `degree` in (lambda - centre) fitted to (wavelengths, values) within `window`. Calling it outside
    the window raises ValueError. max_residual is the fit's largest deviation from the table inside the window."""
    wavelengths: np.ndarray
    values: np.ndarray
    window: Tuple[float, float]
    degree: int = 6
    coefficients: np.ndarray = field(init=False, repr=False)
    centre: float = field(init=False)
    max_residual: float = field(init=False)
    points: int = field(init=False)

    def __post_init__(self):
        wl = np.asarray(self.wavelengths, float)
        val = np.asarray(self.values, float)
        lo, hi = self.window
        inside = (wl >= lo) & (wl <= hi)
        if inside.sum() < self.degree + 3:
            raise ValueError(f"only {inside.sum()} table points in {self.window}; need more than degree + 2")
        self.centre = 0.5 * (lo + hi)
        self.coefficients = np.polyfit(wl[inside] - self.centre, val[inside], self.degree)
        self.max_residual = float(np.abs(np.polyval(self.coefficients, wl[inside] - self.centre) - val[inside]).max())
        self.points = int(inside.sum())

    def __call__(self, wavelength):
        w = np.asarray(wavelength, float)
        lo, hi = self.window
        if np.any(w < lo) or np.any(w > hi):
            raise ValueError(f"wavelength {wavelength} outside the fit window {self.window} um")
        return np.polyval(self.coefficients, w - self.centre)

    def derivative(self, wavelength, order: int = 1):
        return np.polyval(np.polyder(self.coefficients, order), np.asarray(wavelength, float) - self.centre)


@dataclass
class Lorentzian:
    """Permittivity eps_inf + sum_k sigma_k lambda^2 / (lambda^2 - pole_k^2) (lossless; poles and wavelength in um)."""
    eps_inf: float
    poles: Sequence[float]
    sigmas: Sequence[float]

    def __call__(self, wavelength):
        w2 = np.square(np.asarray(wavelength, float))
        return self.eps_inf + sum(s * w2 / (w2 - p ** 2) for p, s in zip(self.poles, self.sigmas))

    def index(self, wavelength):
        return np.sqrt(self(wavelength))


@dataclass
class Sellmeier:
    """Index from a Sellmeier equation n^2 = 1 + sum_k A_k lambda^2 / (lambda^2 - B_k); terms are (A_k, B_k), B_k in
    um^2. Calling it returns the index (as TableFit does for an index table)."""
    terms: Sequence[Tuple[float, float]]

    def __call__(self, wavelength):
        w2 = np.square(np.asarray(wavelength, float))
        return np.sqrt(1 + sum(a * w2 / (w2 - b) for a, b in self.terms))
