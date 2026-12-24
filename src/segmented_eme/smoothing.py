"""Material tensors on the Yee lattices, with anisotropic subpixel averaging at interfaces.

Each field component's lattice point owns a pixel, its dual cell (grid.Axis.dual_extent). A pixel inside one
material gets that material's tensor. A pixel cut by interfaces gets the average of Kottke et al., Phys. Rev. E 77,
036611 (2008), which is also Meep's: in the frame (n, t1, t2) of the interface normal n (t2 = z, since the geometry
does not vary along z) each material's tensor maps to

    tau(e) = [[-1/e_nn,     e_n1/e_nn,                 e_n2/e_nn               ],
              [ e_1n/e_nn,  e_11 - e_1n e_n1 / e_nn,   e_12 - e_1n e_n2 / e_nn ],
              [ e_2n/e_nn,  e_21 - e_2n e_n1 / e_nn,   e_22 - e_2n e_n2 / e_nn ]],

tau is averaged with the materials' area fractions in the pixel, and the result is mapped back. For isotropic
materials this is the harmonic mean for the field normal to the interface and the arithmetic mean along it, and it
keeps the method second-order accurate where interfaces cut through cells. Area fractions are exact (shapely). The
normal is the principal direction of the length-weighted normals of the interface segments inside the pixel, so it is
exact for a straight interface; pixels with three or more materials average all of them with that one normal.
"""
from typing import Dict, Iterable, Optional

import numpy as np
import shapely

from .geometry import CrossSection
from .grid import Grid, POSITIONS
from .operators import E_COMPONENTS, H_COMPONENTS


def tau(e: np.ndarray) -> np.ndarray:
    """Kottke's tau for tensors e (..., 3, 3) in the interface frame (normal first)."""
    enn = e[..., 0, 0]
    t = np.empty_like(e)
    t[..., 0, 0] = -1 / enn
    t[..., 0, 1:] = e[..., 0, 1:] / enn[..., None]
    t[..., 1:, 0] = e[..., 1:, 0] / enn[..., None]
    t[..., 1:, 1:] = e[..., 1:, 1:] - e[..., 1:, 0, None] * e[..., 0, None, 1:] / enn[..., None, None]
    return t


def tau_inverse(t: np.ndarray) -> np.ndarray:
    tnn = t[..., 0, 0]
    e = np.empty_like(t)
    e[..., 0, 0] = -1 / tnn
    e[..., 0, 1:] = -t[..., 0, 1:] / tnn[..., None]
    e[..., 1:, 0] = -t[..., 1:, 0] / tnn[..., None]
    e[..., 1:, 1:] = t[..., 1:, 1:] - t[..., 1:, 0, None] * t[..., 0, None, 1:] / tnn[..., None, None]
    return e


def _normal_frames(nx: np.ndarray, ny: np.ndarray) -> np.ndarray:
    """Rotation matrices (P, 3, 3) whose columns are n, t1 = z x n, t2 = z."""
    r = np.zeros((nx.size, 3, 3))
    r[:, 0, 0], r[:, 1, 0] = nx, ny
    r[:, 0, 1], r[:, 1, 1] = -ny, nx
    r[:, 2, 2] = 1
    return r


def _segment_normals(lines, count: int):
    """Principal unit normal (nx, ny) of the line pieces in each geometry (length-weighted), and whether any."""
    parts, parent = shapely.get_parts(lines, return_index=True)
    sxx, sxy, syy = np.zeros(count), np.zeros(count), np.zeros(count)
    if len(parts):
        coords, idx = shapely.get_coordinates(parts, return_index=True)
        same = idx[1:] == idx[:-1]
        d = (coords[1:] - coords[:-1])[same]
        owner = parent[idx[:-1][same]]
        length = np.hypot(d[:, 0], d[:, 1])
        ok = length > 0
        d, owner, length = d[ok], owner[ok], length[ok]
        n = np.stack([-d[:, 1], d[:, 0]], axis=1) / length[:, None]
        np.add.at(sxx, owner, length * n[:, 0] ** 2)
        np.add.at(sxy, owner, length * n[:, 0] * n[:, 1])
        np.add.at(syy, owner, length * n[:, 1] ** 2)
    # Principal eigenvector of [[sxx, sxy], [sxy, syy]].
    angle = 0.5 * np.arctan2(2 * sxy, sxx - syy)
    has = (sxx + syy) > 0
    return np.cos(angle), np.sin(angle), has


def sample(cross_section: CrossSection, grid: Grid, components: Iterable[str] = E_COMPONENTS,
           which: str = "eps", smoothing: bool = True, wavelength: Optional[float] = None) -> Dict[str, np.ndarray]:
    """Tensors (Nx, Ny, 3, 3) of `which` ('eps' or 'mu') on each component's lattice. A cross-section with dispersive
    materials needs the vacuum wavelength (um) to evaluate them at."""
    if cross_section.dispersive:
        if wavelength is None:
            raise ValueError("the cross-section has dispersive materials: pass the wavelength")
        cross_section = cross_section.at(wavelength)
    components = tuple(components)
    mats = cross_section.materials()
    get = (lambda m: m.eps) if which == "eps" else (lambda m: m.mu)
    if which == "mu" and all(np.allclose(m.mu, np.eye(3)) for m in mats):
        return {c: np.broadcast_to(np.eye(3, dtype=complex), (*grid.shape, 3, 3)).copy() for c in components}
    pad = 1.0 + max(grid.x.boundaries[-1] - grid.x.boundaries[0], grid.y.boundaries[-1] - grid.y.boundaries[0])
    bounds = (grid.x.boundaries[0] - pad, grid.y.boundaries[0] - pad, grid.x.boundaries[-1] + pad,
              grid.y.boundaries[-1] + pad)
    regions = cross_section.regions(bounds)
    region_tensors = np.array([get(m) for m, _ in regions])
    boundary = shapely.union_all([g.boundary for _, g in regions])
    out = {}
    for c in components:
        kx, ky = POSITIONS[c]
        x0, x1 = grid.x.dual_extent(kx)
        y0, y1 = grid.y.dual_extent(ky)
        xc, yc = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        X, Y = np.meshgrid(xc, yc, indexing="ij")
        background = next(i for i, (m, _) in enumerate(regions) if m is cross_section.background)
        label = np.full(X.shape, background)              # points exactly on a boundary are fixed below
        for r, (_, geom) in enumerate(regions):
            label[shapely.contains_xy(geom, X, Y)] = r
        t = region_tensors[label].copy()
        if smoothing:
            bx0, by0 = np.meshgrid(x0, y0, indexing="ij")
            bx1, by1 = np.meshgrid(x1, y1, indexing="ij")
            boxes = shapely.box(bx0.ravel(), by0.ravel(), bx1.ravel(), by1.ravel())
            tree = shapely.STRtree(boxes)
            hit = np.unique(tree.query(boundary, predicate="intersects"))
            if hit.size:
                sub = boxes[hit]
                area = shapely.area(sub)
                frac = np.stack([shapely.area(shapely.intersection(sub, g)) for _, g in regions], axis=1) / area[:, None]
                mixed = (frac > 1e-12).sum(1) > 1
                if np.any(mixed):
                    sub_m, frac_m, idx_m = sub[mixed], frac[mixed], hit[mixed]
                    nx, ny, has = _segment_normals(shapely.intersection(sub_m, boundary), sub_m.size)
                    rot = _normal_frames(nx, ny)
                    local = np.einsum("pji,rjk,pkl->pril", rot, region_tensors, rot)   # R^T e R per region
                    avg_tau = np.einsum("pr,prij->pij", frac_m, tau(local))
                    eff = np.einsum("pij,pjk,plk->pil", rot, tau_inverse(avg_tau), rot)
                    flat = t.reshape(-1, 3, 3)
                    flat[idx_m[has]] = eff[has]
                    t = flat.reshape(t.shape)
                # Pixels touched only along an edge or at a point: the material that fills them.
                pure = ~mixed
                if np.any(pure):
                    flat = t.reshape(-1, 3, 3)
                    flat[hit[pure]] = region_tensors[np.argmax(frac[pure], axis=1)]
                    t = flat.reshape(t.shape)
        out[c] = t
    return out


def sample_eps_mu(cross_section: CrossSection, grid: Grid, smoothing: bool = True,
                  wavelength: Optional[float] = None):
    """(eps on Ex, Ey, Ez; mu on Hx, Hy, Hz), dispersive materials evaluated at `wavelength` (um)."""
    cross_section = cross_section.at(wavelength) if cross_section.dispersive and wavelength is not None else cross_section
    return (sample(cross_section, grid, E_COMPONENTS, "eps", smoothing, wavelength),
            sample(cross_section, grid, H_COMPONENTS, "mu", smoothing, wavelength))
