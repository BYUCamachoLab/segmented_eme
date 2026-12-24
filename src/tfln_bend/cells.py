"""The x-cut TFLN ridge, its materials at a given heading, and the solver grid shared by all EME cells.

Cross-section: a 0.6 um x-cut LN film etched 0.3 um deep into a ridge with a 1.2 um top width and 55 degree
sidewalls, on a 0.3 um slab, with buried oxide below and oxide cladding above (both fused silica).

Solver frame (segmented_eme.grid): x lateral (towards the centre of curvature), y vertical (0 at the slab top), z along
the guide. The guide frame of geometry.rotated_ln_tensor is (s, u, v) = (z, x, y).

Material models (materials()):
- 'constant': the indices at 1.55 um (materials.constant_indices), oxide and cladding one Material, so no interface
  is drawn between them. Used for the constant-index validation against FDTD.
- 'table': the Sellmeier equations evaluated at each wavelength (dispersive runs).
- 'fit': the Lorentzian band fit the dispersive FDTD reference uses (materials.band_fit), for like-for-like comparisons.

The LN tensor is the full rotated tensor ('full') or one of the diagonal stand-ins of geometry.diagonal_approximation
('arithmetic', 'harmonic', 'schur'), which drop the s-u coupling.
"""
from typing import Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import box

from segmented_eme.geometry import CrossSection, DispersiveMaterial, Material, from_suv, trapezoid
from segmented_eme.grid import Grid, graded_axis

from . import materials as mat
from .geometry import diagonal_approximation, rotated_ln_tensor

N_1550 = mat.constant_indices(1.55)
LN_INDEX = mat.ln_xcut(N_1550)          # (n_x, n_y, n_z) in the chip frame
OXIDE_INDEX = N_1550["box"]
CLADDING_INDEX = N_1550["cvd"]

ETCH_DEPTH = 0.3
SLAB_THICKNESS = 0.3
TOP_WIDTH = 1.2
SIDEWALL_ANGLE = 55.0                   # degrees from the horizontal
BASE_WIDTH = TOP_WIDTH + 2 * ETCH_DEPTH / np.tan(np.radians(SIDEWALL_ANGLE))

MATERIAL_MODELS = ("constant", "table", "fit")
LN_MODELS = ("full", "arithmetic", "harmonic", "schur")


def ln_tensor(heading: float, model: str = "full", ln_index: Sequence[float] = LN_INDEX) -> np.ndarray:
    """LN's eps in the solver frame for a guide at heading (rad): the full rotated tensor or a diagonal stand-in."""
    t = rotated_ln_tensor(heading, ln_index)
    if model != "full":
        t = np.diag(diagonal_approximation(t, model))
    return from_suv(t)


def materials(model: str = "constant", heading: float = 0.0, ln_model: str = "full",
              ln_index: Sequence[float] = LN_INDEX, band: Tuple[float, float] = (1.5, 1.6)):
    """(LN, buried oxide, cladding) for a guide at heading (rad), for a material model in MATERIAL_MODELS (band is
    the Lorentzian fit's, for 'fit')."""
    if model == "constant":
        clad = Material.isotropic(CLADDING_INDEX, "cladding")
        oxide = clad if OXIDE_INDEX == CLADDING_INDEX else Material.isotropic(OXIDE_INDEX, "oxide")
        ln = Material(ln_tensor(heading, ln_model, ln_index), name=f"LN {ln_model} {np.degrees(heading):.2f} deg")
        return ln, oxide, clad
    idx = mat.index_models(model, tuple(band))
    o, e = idx["ln_o"], idx["ln_e"]

    def ln_eps(wl):
        no, ne = float(o(wl)), float(e(wl))
        return ln_tensor(heading, ln_model, (no, ne, no))      # x-cut: extraordinary along chip y
    tag = model + (f" {band[0]}-{band[1]}" if model == "fit" else "")
    ln = DispersiveMaterial(ln_eps, name=f"LN {ln_model} {np.degrees(heading):.2f} deg ({tag})")
    return (ln, DispersiveMaterial.isotropic(idx["box"], f"buried oxide ({tag})"),
            DispersiveMaterial.isotropic(idx["cvd"], f"cladding ({tag})"))


def ridge_cross_section(ln, oxide=None, cladding=None, far: float = 1e3) -> CrossSection:
    """The ridge on its slab, oxide below and cladding above. Without oxide or cladding, the constant indices are used;
    an oxide that is the cladding object itself is not drawn."""
    clad = cladding if cladding is not None else Material.isotropic(CLADDING_INDEX, "cladding")
    if oxide is None and OXIDE_INDEX != CLADDING_INDEX:
        oxide = Material.isotropic(OXIDE_INDEX, "oxide")
    xs = CrossSection(clad)
    if oxide is not None and oxide is not clad:
        xs.add(box(-far, -far, far, -SLAB_THICKNESS), oxide)
    xs.add(box(-far, -SLAB_THICKNESS, far, 0.0), ln)
    xs.add(trapezoid(0.0, 0.0, BASE_WIDTH, TOP_WIDTH, ETCH_DEPTH), ln)
    return xs


def ridge_grid(fine: float, coarse: float, x_range: Tuple[float, float] = (-4.0, 4.0),
               y_range: Tuple[float, float] = (-2.5, 2.5), pml: float = 1.0, grading: float = 1.15,
               fine_margin: float = 0.3, pml_spec: Optional[dict] = None) -> Grid:
    """Graded grid: `fine` over the ridge and slab (plus fine_margin), growing to `coarse` outside, with the slab
    bottom, slab top and ridge top on cell boundaries, and PML of thickness pml around [x_range] x [y_range]."""
    spec = dict(reflection=1e-10, n_ref=CLADDING_INDEX)
    spec.update(pml_spec or {})
    hx = BASE_WIDTH / 2 + fine_margin
    gx = graded_axis(*x_range, coarse, fine_regions=[(-hx, hx, fine)], grading=grading, pml=pml, pml_spec=spec)
    gy = graded_axis(*y_range, coarse,
                     fine_regions=[(-SLAB_THICKNESS - fine_margin, ETCH_DEPTH + fine_margin, fine)],
                     snap=(-SLAB_THICKNESS, 0.0, ETCH_DEPTH), grading=grading, pml=pml, pml_spec=spec)
    return Grid(gx, gy)
