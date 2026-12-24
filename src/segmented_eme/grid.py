"""Rectilinear (non-uniform) 2D Yee grid for the cross-section mode solver, with PML by complex coordinate stretching.

Coordinates: the cross-section is the (x, y) plane and modes propagate along z as exp(i (beta z - omega t)). For the
EME of a waveguide bend, x is the lateral coordinate (towards the centre of curvature), y the vertical one and z the
arc length s. Lengths are in micrometres.

Each axis has N cells with boundaries b[0..N] and centres c[0..N-1]. "Integer" points are the boundaries b[0..N-1]
(b[N] is the far wall), "half" points the centres. The field components sit at (x, y):

    Ex (c, b)   Ey (b, c)   Ez (b, b)   Hx (b, c)   Hy (c, b)   Hz (c, c)

so every component array has shape (Nx, Ny), and Ex/Hy and Ey/Hx share positions: the transverse cross product
E x H . z = Ex Hy - Ey Hx pairs co-located values, with no interpolation.

Walls: E vanishes beyond the last integer point (PEC at b[N]) and the derivative operators are made adjoint, so the
low side is a PMC wall at c[-1] = b[0] - (c[0] - b[0]). With 'periodic', b[N] wraps to b[0]. Physical domains end in
PML, so the walls only matter in the analytic tests.

PML: each axis may carry a layer at either end; there the spacing h becomes s h with s = 1 + i sigma_max (d / L)^m
(d the depth into the layer, L its thickness). sigma_max follows from the reflection wanted at normal incidence for a
medium of index n_ref, R = exp(-2 k0 n_ref sigma_max L / (m + 1)), so it depends on the wavelength.
"""
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np

COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
# Position type of each component along (x, y): 'i' = integer (cell boundary), 'h' = half (cell centre).
POSITIONS = {"Ex": ("h", "i"), "Ey": ("i", "h"), "Ez": ("i", "i"),
             "Hx": ("i", "h"), "Hy": ("h", "i"), "Hz": ("h", "h")}


@dataclass(frozen=True)
class PMLSpec:
    """A PML layer of a given thickness (um) at one end of an axis."""
    thickness: float
    order: int = 3
    reflection: float = 1e-8
    n_ref: float = 1.45
    sigma_max: Optional[float] = None    # overrides reflection/n_ref when set

    def sigma(self, k0: float) -> float:
        if self.sigma_max is not None:
            return self.sigma_max
        return -(self.order + 1) * np.log(self.reflection) / (2 * k0 * self.n_ref * self.thickness)


@dataclass
class Axis:
    """Cell boundaries b[0..N] of one axis, with optional PML at each end and its wall type."""
    boundaries: np.ndarray
    pml_lo: Optional[PMLSpec] = None
    pml_hi: Optional[PMLSpec] = None
    periodic: bool = False

    def __post_init__(self):
        self.boundaries = np.asarray(self.boundaries, float)
        if self.boundaries.ndim != 1 or self.boundaries.size < 2 or np.any(np.diff(self.boundaries) <= 0):
            raise ValueError("boundaries must be a strictly increasing 1D array of at least 2 values")
        if self.periodic and (self.pml_lo or self.pml_hi):
            raise ValueError("a periodic axis cannot carry PML")

    @property
    def n(self) -> int:
        return self.boundaries.size - 1

    @property
    def integer(self) -> np.ndarray:
        """Integer points b[0..N-1]."""
        return self.boundaries[:-1]

    @property
    def half(self) -> np.ndarray:
        """Half points (cell centres) c[0..N-1]."""
        return 0.5 * (self.boundaries[:-1] + self.boundaries[1:])

    def positions(self, kind: str) -> np.ndarray:
        return self.integer if kind == "i" else self.half

    def half_spacing(self) -> np.ndarray:
        """Real lengths of the cells, located at the half points: b[i+1] - b[i]."""
        return np.diff(self.boundaries)

    def integer_spacing(self) -> np.ndarray:
        """Real lengths of the dual cells, located at the integer points: c[i] - c[i-1]."""
        c = self.half
        if self.periodic:
            period = self.boundaries[-1] - self.boundaries[0]
            prev = np.concatenate([[c[-1] - period], c[:-1]])
        else:
            prev = np.concatenate([[2 * self.boundaries[0] - c[0]], c[:-1]])
        return c - prev

    def dual_extent(self, kind: str) -> Tuple[np.ndarray, np.ndarray]:
        """(lo, hi) real edges of the pixel around each point of the given kind (for subpixel averaging)."""
        c = self.half
        if kind == "h":
            return self.boundaries[:-1].copy(), self.boundaries[1:].copy()
        lo = np.concatenate([[2 * self.boundaries[0] - c[0]], c[:-1]])
        return lo, c.copy()

    def stretch(self, x: np.ndarray, k0: float) -> np.ndarray:
        """PML stretch factor s(x) (1 outside the layers)."""
        x = np.asarray(x, float)
        s = np.ones_like(x, dtype=complex)
        b0, b1 = self.boundaries[0], self.boundaries[-1]
        if self.pml_lo is not None:
            edge = b0 + self.pml_lo.thickness
            d = np.clip((edge - x) / self.pml_lo.thickness, 0, None)
            s = s + 1j * self.pml_lo.sigma(k0) * np.minimum(d, 1) ** self.pml_lo.order * (x < edge)
        if self.pml_hi is not None:
            edge = b1 - self.pml_hi.thickness
            d = np.clip((x - edge) / self.pml_hi.thickness, 0, None)
            s = s + 1j * self.pml_hi.sigma(k0) * np.minimum(d, 1) ** self.pml_hi.order * (x > edge)
        return s

    def interior(self) -> Tuple[float, float]:
        """(lo, hi) of the region outside the PML layers."""
        lo = self.boundaries[0] + (self.pml_lo.thickness if self.pml_lo else 0.0)
        hi = self.boundaries[-1] - (self.pml_hi.thickness if self.pml_hi else 0.0)
        return lo, hi


@dataclass
class Grid:
    """The 2D Yee grid: one Axis for x and one for y."""
    x: Axis
    y: Axis

    @property
    def shape(self) -> Tuple[int, int]:
        return self.x.n, self.y.n

    @property
    def size(self) -> int:
        return self.x.n * self.y.n

    def positions(self, component: str) -> Tuple[np.ndarray, np.ndarray]:
        """1D x and y coordinates of a component's lattice."""
        px, py = POSITIONS[component]
        return self.x.positions(px), self.y.positions(py)

    def mesh(self, component: str) -> Tuple[np.ndarray, np.ndarray]:
        """2D (Nx, Ny) coordinate arrays of a component's lattice."""
        xs, ys = self.positions(component)
        return np.meshgrid(xs, ys, indexing="ij")

    def spacing(self, axis: str, kind: str, k0: Optional[float] = None) -> np.ndarray:
        """Lengths of the (dual) cells at the points of one kind along one axis, PML-stretched when k0 is given."""
        ax = self.x if axis == "x" else self.y
        h = ax.half_spacing() if kind == "h" else ax.integer_spacing()
        if k0 is None:
            return h.astype(float)
        return h * ax.stretch(ax.positions(kind), k0)

    def weights(self, component: str, k0: Optional[float] = None) -> np.ndarray:
        """Area of each point's dual cell, flattened (C order, index i * Ny + j). Complex (stretched) with k0 given,
        real without: the first is the measure of the overlap integrals, the second of power."""
        px, py = POSITIONS[component]
        return np.outer(self.spacing("x", px, k0), self.spacing("y", py, k0)).ravel()

    def pml_mask(self, component: str) -> np.ndarray:
        """True at lattice points inside any PML layer, shape (Nx, Ny)."""
        xs, ys = self.mesh(component)
        xlo, xhi = self.x.interior()
        ylo, yhi = self.y.interior()
        return (xs < xlo) | (xs > xhi) | (ys < ylo) | (ys > yhi)


def uniform_axis(lo: float, hi: float, step: float, pml: float = 0.0, pml_spec: Optional[dict] = None,
                 periodic: bool = False) -> Axis:
    """Uniform axis over [lo, hi], extended by PML layers of thickness pml at both ends (if pml > 0). The step is
    adjusted so that lo and hi fall on cell boundaries."""
    pml_spec = pml_spec or {}
    n_core = max(1, int(round((hi - lo) / step)))
    h = (hi - lo) / n_core
    n_pml = int(round(pml / h)) if pml > 0 else 0
    b = lo - n_pml * h + h * np.arange(n_core + 2 * n_pml + 1)
    spec = PMLSpec(thickness=n_pml * h, **pml_spec) if n_pml else None
    return Axis(b, pml_lo=spec, pml_hi=spec, periodic=periodic)


def graded_axis(lo: float, hi: float, coarse: float, fine_regions: Sequence[Tuple[float, float, float]] = (),
                snap: Sequence[float] = (), grading: float = 1.2, pml: float = 0.0,
                pml_spec: Optional[dict] = None) -> Axis:
    """Non-uniform axis over [lo, hi]: step `fine` inside each (start, end, fine) region, growing by at most
    `grading` per cell away from them up to `coarse`. Every snap point (material interfaces) and region edge is a cell
    boundary. PML layers of thickness pml are added at both ends with the coarse step."""
    breaks = sorted({lo, hi, *[v for r in fine_regions for v in r[:2]], *[s for s in snap if lo < s < hi]})

    def target(xv: np.ndarray) -> np.ndarray:
        step = np.full_like(xv, coarse)
        for a, b, fine in fine_regions:
            d = np.where((xv >= a) & (xv <= b), 0.0, np.minimum(np.abs(xv - a), np.abs(xv - b)))
            # Geometric growth from the region edge: after distance d at growth g the step is fine + d (g - 1).
            step = np.minimum(step, fine + d * (grading - 1))
        return step

    nodes = [breaks[0]]
    for a, b in zip(breaks[:-1], breaks[1:]):
        # Place nodes at equal increments of the cell count n(x) = int dx / step(x), rounded to whole cells.
        xs = np.linspace(a, b, 4001)
        density = 1 / target(xs)
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(xs))])
        n = max(1, int(np.ceil(cum[-1] - 1e-9)))
        nodes.extend(np.interp(np.linspace(0, cum[-1], n + 1)[1:], cum, xs).tolist())
    b = np.array(nodes)
    spec = None
    if pml > 0:
        n_pml = max(1, int(round(pml / coarse)))
        h = pml / n_pml
        b = np.concatenate([b[0] - h * np.arange(n_pml, 0, -1), b, b[-1] + h * np.arange(1, n_pml + 1)])
        spec = PMLSpec(thickness=pml, **(pml_spec or {}))
    return Axis(b, pml_lo=spec, pml_hi=spec)
