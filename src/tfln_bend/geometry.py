"""The bend's centreline, its division into EME cells, and the LN tensor along it.

The bend is the 90 degree half of a symmetric 180 degree racetrack bend: the first half of a p = 0.5 Euler bend, i.e.
a clothoid whose curvature ramps linearly from 0 to 1/R over L_c = 2 R (pi/8) while the heading turns 22.5 degrees,
then a circular arc of radius R from 22.5 to 90 degrees. At R = 100 um its length is 196.3495 um. The 180 degree turn
used for validation is this bend followed by its mirror image, joined at the arc ends, so its curvature profile is
symmetric. The FDTD reference (references/meep) draws the same curve with gdsfactory.

Headings theta are measured from +x, the direction the bend starts in, counterclockwise; the bend turns towards +y,
so the centre of curvature is on the +y (left) side.

The crystal is x-cut LN: its extraordinary axis lies in the chip plane, along chip y. As the guide turns, the tensor
seen in the guide's own frame (s along it, u across it in the plane, v up) rotates and gains an s-u off-diagonal
element, eps_su = (eps_y - eps_x) sin(theta) cos(theta) (rotated_ln_tensor).
"""
from dataclasses import dataclass

import numpy as np


def clothoid_length(radius: float) -> float:
    """Length in um of the clothoid that ramps the curvature from 0 to 1/radius (22.5 degrees of turn)."""
    return 2 * radius * np.pi / 8


def bend_length(radius: float) -> float:
    """Arc length in um of the whole 90 degree bend."""
    return clothoid_length(radius) + radius * (np.pi / 2 - np.pi / 8)


def curvature(s, radius: float):
    """Curvature in 1/um at arc length s (um) along the bend."""
    s = np.asarray(s, dtype=float)
    lc = clothoid_length(radius)
    return np.where(s < lc, s / (radius * lc), 1 / radius)


def heading(s, radius: float):
    """Heading in rad (from +x, counterclockwise) at arc length s (um): the integral of the curvature."""
    s = np.asarray(s, dtype=float)
    lc = clothoid_length(radius)
    return np.where(s < lc, s ** 2 / (2 * radius * lc), np.pi / 8 + (s - lc) / radius)


def centreline(s, radius: float) -> np.ndarray:
    """(N, 2) points in um of the centreline at arc lengths s, starting at the origin heading +x."""
    from scipy.special import fresnel
    s = np.atleast_1d(np.asarray(s, dtype=float))
    lc = clothoid_length(radius)
    a = np.sqrt(np.pi * radius * lc)
    fs, fc = fresnel(np.minimum(s, lc) / a)
    x, y = a * fc, a * fs
    fs_c, fc_c = fresnel(lc / a)
    xc, yc, th_c = a * fc_c, a * fs_c, np.pi / 8
    arc = s > lc
    th = heading(s, radius)
    # On the circular part: centre of curvature one radius to the left of the clothoid's end.
    x = np.where(arc, xc + radius * (np.sin(th) - np.sin(th_c)), x)
    y = np.where(arc, yc - radius * (np.cos(th) - np.cos(th_c)), y)
    return np.column_stack([x, y])


def turn_heading(s, radius: float):
    """Heading in rad along the 180 degree turn: the 90 degree bend, then its mirror image joined at the arc ends."""
    s = np.asarray(s, dtype=float)
    length = bend_length(radius)
    return np.where(s <= length, heading(s, radius), np.pi - heading(2 * length - s, radius))


def path_length(radius: float, turn: bool = False) -> float:
    """Arc length in um of the 90 degree bend, or of the 180 degree turn."""
    return (2 if turn else 1) * bend_length(radius)


@dataclass(frozen=True)
class BendCell:
    """One EME cell: the piece of the bend between arc lengths s_start and s_end (um).

    curvature is the cell's mean curvature (its turn divided by its length, 1/um), so the cells together turn exactly
    90 (or 180) degrees; heading is the heading at the cell's midpoint (rad), which sets the crystal axes its modes see.
    """
    s_start: float
    s_end: float
    curvature: float
    heading: float

    @property
    def length(self) -> float:
        return self.s_end - self.s_start


def bend_cells(radius: float, num_cells: int, turn: bool = False) -> list:
    """The 90 degree bend, or with turn the 180 degree turn, divided into num_cells cells of equal arc length."""
    head = (lambda s: turn_heading(s, radius)) if turn else (lambda s: heading(s, radius))
    edges = np.linspace(0.0, path_length(radius, turn), num_cells + 1)
    turns = head(edges)
    mids = head((edges[:-1] + edges[1:]) / 2)
    return [BendCell(float(edges[i]), float(edges[i + 1]),
                     float((turns[i + 1] - turns[i]) / (edges[i + 1] - edges[i])), float(mids[i]))
            for i in range(num_cells)]


def rotated_ln_tensor(theta: float, ln_index) -> np.ndarray:
    """The LN permittivity tensor in the guide's own frame (s, u, v) for a guide heading at theta (rad) from the
    crystal's x axis. ln_index is (n_x, n_y, n_z) in the chip frame (x-cut: extraordinary along y), or a 3 x 3
    permittivity tensor in the chip frame for a crystal in any orientation (tfln_bend.biaxial), complex if lossy or
    gyrotropic;
    u = (-sin theta, cos theta) is the left-hand side of the guide."""
    crystal = np.asarray(ln_index)
    crystal = crystal if np.iscomplexobj(crystal) else crystal.astype(float)
    chip = crystal if crystal.shape == (3, 3) else np.diag(np.square(crystal))
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])   # rows: s, u, v in chip coordinates
    return rot @ chip @ rot.T


def diagonal_approximation(tensor: np.ndarray, model: str) -> np.ndarray:
    """A diagonal (eps_ss, eps_uu, eps_vv) standing in for a guide-frame tensor with an s-u off-diagonal element, for
    comparison with the full tensor.

    'arithmetic' drops the off-diagonal element. 'harmonic' takes 1 / (eps^-1)_ii for s and u, the index of a plane
    wave whose D lies along that axis (the angle-interpolated index often used for x-cut bends). 'schur' is harmonic
    for u (the TE mode's main field) and arithmetic for s.
    """
    diag = np.diag(tensor).copy()
    inv_diag = np.diag(np.linalg.inv(tensor))
    if model == "arithmetic":
        return diag
    if model == "harmonic":
        return np.array([1 / inv_diag[0], 1 / inv_diag[1], diag[2]])
    if model == "schur":
        return np.array([diag[0], 1 / inv_diag[1], diag[2]])
    raise ValueError(f"unknown diagonal model {model!r}")
