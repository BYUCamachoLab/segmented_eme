"""Cross-section geometry, materials and the bent-waveguide transform.

A CrossSection is a background material plus polygons (shapely) painted in order, later over earlier. Regions of
the same Material object merge, so a ridge drawn on a slab of the same material has no interface between them.

Dispersive media: a DispersiveMaterial gives its tensors as functions of the vacuum wavelength (um), and
CrossSection.at(wavelength) replaces each one by its Material at that wavelength (one object per material, so regions
still merge). smoothing.sample_eps_mu(..., wavelength=...) does that before sampling. See dispersion.py for tabulated
and Lorentzian index models.

Tensors are 3 x 3 in the solver frame (x lateral, y vertical, z along the guide; grid.py). For a guide frame
(s along the guide, u lateral, v vertical), the solver frame is (x, y, z) = (u, v, s): see from_suv().

Bent waveguide: in the frame that follows a bend of curvature kappa (centre of curvature on +x, so the local radius
is R - x), the fields obey the straight-guide equations with the media (h = 1 - kappa x)

    eps' = h L^-1 eps L^-1,   mu' = h L^-1 mu L^-1,   L = diag(1, 1, h):
    eps'_xx = h eps_xx, eps'_yy = h eps_yy, eps'_zz = eps_zz / h, eps'_xy = h eps_xy, eps'_xz = eps_xz, eps'_yz = eps_yz,

exactly: a coordinate transformation of Maxwell's equations is equivalent to a change of eps and mu (Ward and Pendry,
J. Mod. Opt. 43, 773, 1996; for bent guides, Shyroki, IEEE Trans. Microw. Theory Techn. 56, 414, 2008). The
transformed x and y field components are the physical ones, and z is the arc length along the guide's centre line.
"""
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import shapely
from shapely.geometry import Polygon, box


@dataclass(eq=False)
class Material:
    """A non-dispersive material: eps and mu tensors in the solver frame. Compared by identity."""
    eps: np.ndarray
    mu: np.ndarray = field(default_factory=lambda: np.eye(3))
    name: str = ""

    dispersive = False

    def __post_init__(self):
        self.eps = np.asarray(self.eps, complex).reshape(3, 3)
        self.mu = np.asarray(self.mu, complex).reshape(3, 3)

    def at(self, wavelength: float) -> "Material":
        return self

    @classmethod
    def isotropic(cls, index: float, name: str = "") -> "Material":
        return cls(index ** 2 * np.eye(3), name=name)

    @classmethod
    def diagonal(cls, indices: Sequence[float], name: str = "") -> "Material":
        return cls(np.diag(np.square(indices)), name=name)

    @classmethod
    def from_suv(cls, eps_suv: np.ndarray, name: str = "") -> "Material":
        """From a tensor in the guide frame (s, u, v) ordering (bend_path.rotated_ln_tensor)."""
        return cls(from_suv(eps_suv), name=name)


@dataclass(eq=False)
class DispersiveMaterial:
    """A material whose eps (and mu) tensors in the solver frame depend on the vacuum wavelength (um): callables
    wavelength -> 3 x 3 tensor. Compared by identity, like Material; at(wavelength) is the Material at one wavelength."""
    eps: Callable[[float], np.ndarray]
    mu: Optional[Callable[[float], np.ndarray]] = None
    name: str = ""

    dispersive = True

    def at(self, wavelength: float) -> Material:
        mu = np.eye(3) if self.mu is None else self.mu(wavelength)
        return Material(self.eps(wavelength), mu, name=f"{self.name} at {wavelength:g} um")

    @classmethod
    def isotropic(cls, index: Callable[[float], float], name: str = "") -> "DispersiveMaterial":
        """From an index function n(wavelength)."""
        return cls(lambda wl: float(index(wl)) ** 2 * np.eye(3), name=name)

    @classmethod
    def diagonal(cls, indices: Callable[[float], Sequence[float]], name: str = "") -> "DispersiveMaterial":
        """From a function wavelength -> (n_x, n_y, n_z) in the solver frame."""
        return cls(lambda wl: np.diag(np.square(np.asarray(indices(wl), float))), name=name)

    @classmethod
    def from_suv(cls, eps_suv: Callable[[float], np.ndarray], name: str = "") -> "DispersiveMaterial":
        """From a function wavelength -> tensor in the guide frame (s, u, v) ordering."""
        return cls(lambda wl: from_suv(eps_suv(wl)), name=name)


AnyMaterial = Union[Material, DispersiveMaterial]


def from_suv(t: np.ndarray) -> np.ndarray:
    """(s, u, v) ordered tensor -> solver frame (x, y, z) = (u, v, s)."""
    perm = [1, 2, 0]
    return np.asarray(t)[np.ix_(perm, perm)]


@dataclass
class CrossSection:
    background: AnyMaterial
    shapes: List[Tuple[Polygon, AnyMaterial]] = field(default_factory=list)

    def add(self, polygon: Polygon, material: AnyMaterial) -> "CrossSection":
        self.shapes.append((polygon, material))
        return self

    def materials(self) -> List[AnyMaterial]:
        out = [self.background]
        for _, m in self.shapes:
            if all(m is not o for o in out):
                out.append(m)
        return out

    @property
    def dispersive(self) -> bool:
        return any(m.dispersive for m in self.materials())

    def at(self, wavelength: float) -> "CrossSection":
        """This cross-section at one wavelength: every DispersiveMaterial replaced by its Material there, one object
        per material, so that regions of the same material still merge. Itself if nothing is dispersive."""
        if not self.dispersive:
            return self
        table = {id(m): m.at(wavelength) for m in self.materials()}
        return CrossSection(table[id(self.background)], [(p, table[id(m)]) for p, m in self.shapes])

    def regions(self, bounds: Tuple[float, float, float, float]) -> List[Tuple[Material, object]]:
        """Disjoint regions within bounds (xmin, ymin, xmax, ymax), one per material."""
        frame = box(*bounds)
        covered = []
        painted = []
        for poly, mat in reversed(self.shapes):           # later shapes win
            geom = poly.intersection(frame)
            for c in covered:
                geom = geom.difference(c)
            covered.append(poly)
            painted.append((mat, geom))
        background = frame
        for poly, _ in self.shapes:
            background = background.difference(poly)
        painted.append((self.background, background))
        merged: List[Tuple[Material, object]] = []
        for mat in self.materials():
            geoms = [g for m, g in painted if m is mat and not g.is_empty]
            if geoms:
                merged.append((mat, shapely.union_all(geoms)))
        return merged


def trapezoid(x_center: float, y_bottom: float, base_width: float, top_width: float, height: float) -> Polygon:
    """Symmetric trapezoid (a ridge with sloped sidewalls)."""
    return Polygon([(x_center - base_width / 2, y_bottom), (x_center + base_width / 2, y_bottom),
                    (x_center + top_width / 2, y_bottom + height), (x_center - top_width / 2, y_bottom + height)])


def bend_transform(tensors: Dict[str, np.ndarray], grid, curvature: float) -> Dict[str, np.ndarray]:
    """Applies the conformal bend map to tensors sampled on the grid's lattices (see the module docstring)."""
    if curvature == 0:
        return tensors
    out = {}
    for c, t in tensors.items():
        xs, _ = grid.mesh(c)
        h = (1 - curvature * xs)[..., None, None]
        lam_inv = np.ones((*xs.shape, 3))
        lam_inv[..., 2] = 1 / (1 - curvature * xs)
        out[c] = h * lam_inv[..., :, None] * t * lam_inv[..., None, :]
    return out
