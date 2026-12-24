"""Finite-difference operators on the 2D Yee grid (grid.py) and the assembly of the mode eigenproblem.

With fields exp(i (beta z - omega t)), H scaled by the vacuum impedance (H := eta0 H) and k0 = omega / c, Maxwell's
equations read curl E = i k0 mu H, curl H = -i k0 eps E. Their z components give Ez and Hz from the transverse
fields; the transverse components then give the eigenproblem, linear in beta, for x = (Ex, Ey, Hx, Hy):

    beta Ex =  k0 (mu H)_y - i dx Ez        beta Hx = -k0 (eps E)_y - i dx Hz
    beta Ey = -k0 (mu H)_x - i dy Ez        beta Hy =  k0 (eps E)_x - i dy Hz

that is beta x = M x (4N unknowns for N grid points). If neither tensor couples z to x or y, M = [[0, P], [Q, 0]]
and beta^2 Et = P Q Et (2N unknowns).

Discretization:
- Forward differences take integer points to half points, backward differences the reverse, and the backward one is
  the weighted adjoint of the forward one, D_b = -W_int^-1 D_f^T W_half, PML stretching included (complex W).
- Material tensors are sampled at each component's own lattice (smoothing.py). A diagonal element acts pointwise. An
  off-diagonal element couples two lattices through the sub-cells their pixels share (quarter cells for x-y pairs,
  half cells for pairs with z), weighted by the shared area and the mean of the element at the two points. The
  coupling of a to b is then the transpose of b to a.
- So the weighted operators (Sigma Q, Sigma^T P, with Sigma the cross-product pairing of grid.py) are exactly
  symmetric, and modes with different beta^2 are orthogonal under the discrete, unconjugated, PML-stretched overlap
  sum(W_Ex Ex Hy - W_Ey Ey Hx). Overlaps taken with any other quadrature are orthogonal only approximately, and the
  EME interfaces (eme.py) rely on the exact property.
"""
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import scipy.sparse as sp

from .grid import Axis, Grid, POSITIONS

E_COMPONENTS = ("Ex", "Ey", "Ez")
H_COMPONENTS = ("Hx", "Hy", "Hz")
AXES = {"x": 0, "y": 1, "z": 2}


def _stretched(axis: Axis, kind: str, k0: Optional[float]) -> np.ndarray:
    h = axis.half_spacing() if kind == "h" else axis.integer_spacing()
    if k0 is None:
        return h.astype(complex)
    return h * axis.stretch(axis.positions(kind), k0)


def forward_1d(axis: Axis, k0: Optional[float]) -> sp.csr_matrix:
    """(N x N) forward difference, integer points -> half points; zero beyond the last point unless periodic."""
    n = axis.n
    h = _stretched(axis, "h", k0)
    rows = np.arange(n)
    nxt = rows + 1
    data_next = 1 / h
    keep = nxt < n
    if axis.periodic:
        nxt = nxt % n
        keep = np.ones(n, bool)
    d = sp.coo_matrix((np.concatenate([-1 / h, data_next[keep]]),
                       (np.concatenate([rows, rows[keep]]), np.concatenate([rows, nxt[keep]]))), shape=(n, n))
    return d.tocsr()


def backward_1d(axis: Axis, k0: Optional[float]) -> sp.csr_matrix:
    """(N x N) backward difference, half points -> integer points: the weighted adjoint -W_i^-1 D_f^T W_h."""
    wi = _stretched(axis, "i", k0)
    wh = _stretched(axis, "h", k0)
    return (-sp.diags(1 / wi) @ forward_1d(axis, k0).T @ sp.diags(wh)).tocsr()


def pair_lengths_1d(axis: Axis, kind_a: str, kind_b: str, k0: Optional[float]) -> sp.csr_matrix:
    """(N x N) shared lengths of the pixels of points of kind_a (rows) and kind_b (columns) along one axis, stretched
    at their midpoints. Same kind: the point's own pixel. Half point c[i] with integer points b[i], b[i+1]: the
    half-cells between them. Pairs reaching past a non-periodic wall are dropped (the field there is zero)."""
    n = axis.n
    if kind_a == kind_b:
        return sp.diags(_stretched(axis, kind_a, k0)).tocsr()
    b = axis.boundaries
    c = axis.half
    s = (lambda x: np.ones_like(x, complex)) if k0 is None else (lambda x: axis.stretch(x, k0))
    rows = np.arange(n)
    left = (c - b[:-1]) * s(0.5 * (c + b[:-1]))          # c[i] with b[i]
    right = (b[1:] - c) * s(0.5 * (c + b[1:]))           # c[i] with b[i+1]
    nxt = rows + 1
    keep = nxt < n
    if axis.periodic:
        nxt, keep = nxt % n, np.ones(n, bool)
    m = sp.coo_matrix((np.concatenate([left, right[keep]]),
                       (np.concatenate([rows, rows[keep]]), np.concatenate([rows, nxt[keep]]))), shape=(n, n)).tocsr()
    return m if kind_a == "h" else m.T.tocsr()


@dataclass
class Derivatives:
    """2D difference operators (flattened C order, index i * Ny + j)."""
    dxf: sp.csr_matrix
    dyf: sp.csr_matrix
    dxb: sp.csr_matrix
    dyb: sp.csr_matrix


def derivatives(grid: Grid, k0: Optional[float]) -> Derivatives:
    ix, iy = sp.identity(grid.x.n, format="csr"), sp.identity(grid.y.n, format="csr")
    return Derivatives(dxf=sp.kron(forward_1d(grid.x, k0), iy, format="csr"),
                       dyf=sp.kron(ix, forward_1d(grid.y, k0), format="csr"),
                       dxb=sp.kron(backward_1d(grid.x, k0), iy, format="csr"),
                       dyb=sp.kron(ix, backward_1d(grid.y, k0), format="csr"))


def pair_areas(grid: Grid, comp_a: str, comp_b: str, k0: Optional[float]) -> sp.csr_matrix:
    """(N x N) shared pixel areas between the lattices of two components."""
    (ax, ay), (bx, by) = POSITIONS[comp_a], POSITIONS[comp_b]
    return sp.kron(pair_lengths_1d(grid.x, ax, bx, k0), pair_lengths_1d(grid.y, ay, by, k0), format="csr")


def material_blocks(grid: Grid, tensors: Dict[str, np.ndarray], components, k0: Optional[float]):
    """The weighted material operator K (3 x 3 blocks of N x N): K[a][a] = diag(W_a t_aa), and for a != b,
    K[a][b][p, q] = area_pq (t_ab[p] + t_ab[q]) / 2, with t the tensor sampled on each lattice; so K[b][a] = K[a][b]^T
    for a symmetric (reciprocal) tensor, and K(t^T) = K(t)^T for any.
    tensors[c] has shape (Nx, Ny, 3, 3): the full tensor at the points of component c. Returns (K, W) with W[c] the
    (stretched) pixel areas."""
    w = {c: grid.weights(c, k0) for c in components}
    k = [[None] * 3 for _ in range(3)]
    reciprocal = is_reciprocal(tensors)

    def coupling(a, b):
        ca, cb = components[a], components[b]
        ta_ab, tb_ab = tensors[ca].reshape(-1, 3, 3)[:, a, b], tensors[cb].reshape(-1, 3, 3)[:, a, b]
        if not (np.any(ta_ab) or np.any(tb_ab)):
            return sp.csr_matrix((grid.size, grid.size), dtype=complex)
        area = pair_areas(grid, ca, cb, k0).tocoo()
        vals = area.data * 0.5 * (ta_ab[area.row] + tb_ab[area.col])
        return sp.coo_matrix((vals, (area.row, area.col)), shape=area.shape).tocsr()

    for a, ca in enumerate(components):
        ta = tensors[ca].reshape(-1, 3, 3)
        k[a][a] = sp.diags(w[ca] * ta[:, a, a]).tocsr()
        for b in range(a + 1, 3):
            k[a][b] = coupling(a, b)
            k[b][a] = k[a][b].T.tocsr() if reciprocal else coupling(b, a)
    return k, w


def is_reciprocal(tensors: Dict[str, np.ndarray], tol: float = 1e-9) -> bool:
    """True if every sampled tensor is symmetric (t = t^T, complex allowed); gyrotropic media are not."""
    return all(np.max(np.abs(t - np.swapaxes(t, -1, -2)), initial=0) <= tol * np.max(np.abs(t), initial=1)
               for t in tensors.values())


def is_mirror_symmetric(eps: Dict[str, np.ndarray], mu: Dict[str, np.ndarray], tol: float = 1e-12) -> bool:
    """True if neither tensor couples z with x or y anywhere (then M = [[0, P], [Q, 0]])."""
    for tensors in (eps, mu):
        for t in tensors.values():
            if np.max(np.abs(t[..., 2, :2]), initial=0) > tol or np.max(np.abs(t[..., :2, 2]), initial=0) > tol:
                return False
    return True


@dataclass
class Operators:
    """The assembled eigenproblem and what is needed to rebuild Ez, Hz and the overlaps."""
    k0: float
    m: sp.csr_matrix                 # (4N x 4N): beta x = M x, x = (Ex, Ey, Hx, Hy)
    ez_from_t: sp.csr_matrix         # (N x 4N): Ez = ez_from_t @ x
    hz_from_t: sp.csr_matrix         # (N x 4N): Hz = hz_from_t @ x
    w_ex: np.ndarray                 # stretched pixel areas of Ex (= Hy) and Ey (= Hx)
    w_ey: np.ndarray
    n: int

    @property
    def p(self) -> sp.csr_matrix:
        return self.m[: 2 * self.n, 2 * self.n:]

    @property
    def q(self) -> sp.csr_matrix:
        return self.m[2 * self.n:, : 2 * self.n]


def assemble(grid: Grid, eps: Dict[str, np.ndarray], mu: Optional[Dict[str, np.ndarray]], wavelength: float
             ) -> Operators:
    """Builds M for the sampled tensors eps (on Ex, Ey, Ez) and mu (on Hx, Hy, Hz; identity if None)."""
    k0 = 2 * np.pi / wavelength
    n = grid.size
    if mu is None:
        eye = np.broadcast_to(np.eye(3), (*grid.shape, 3, 3))
        mu = {c: eye for c in H_COMPONENTS}
    d = derivatives(grid, k0)
    ke, we = material_blocks(grid, eps, E_COMPONENTS, k0)
    km, wm = material_blocks(grid, mu, H_COMPONENTS, k0)
    inv = lambda v: sp.diags(1 / v)                                   # noqa: E731
    # Unweighted couplings: (eps E)_a = sum_b W_a^-1 K[a][b] E_b.
    ee = [[inv(we[E_COMPONENTS[a]]) @ ke[a][b] for b in range(3)] for a in range(3)]
    mm = [[inv(wm[H_COMPONENTS[a]]) @ km[a][b] for b in range(3)] for a in range(3)]
    z = sp.csr_matrix((n, n), dtype=complex)
    eps_zz_inv = sp.diags(1 / eps["Ez"].reshape(-1, 3, 3)[:, 2, 2])
    mu_zz_inv = sp.diags(1 / mu["Hz"].reshape(-1, 3, 3)[:, 2, 2])
    # Ez = eps_zz^-1 [(i/k0)(dxb Hy - dyb Hx) - (eps_zx Ex + eps_zy Ey)], as a row over x = (Ex, Ey, Hx, Hy).
    ez = sp.hstack([-eps_zz_inv @ ee[2][0], -eps_zz_inv @ ee[2][1],
                    -(1j / k0) * eps_zz_inv @ d.dyb, (1j / k0) * eps_zz_inv @ d.dxb]).tocsr()
    # Hz = mu_zz^-1 [-(i/k0)(dxf Ey - dyf Ex) - (mu_zx Hx + mu_zy Hy)].
    hz = sp.hstack([(1j / k0) * mu_zz_inv @ d.dyf, -(1j / k0) * mu_zz_inv @ d.dxf,
                    -mu_zz_inv @ mm[2][0], -mu_zz_inv @ mm[2][1]]).tocsr()
    sel = lambda k: sp.hstack([sp.identity(n) if j == k else z for j in range(4)]).tocsr()   # noqa: E731
    ex, ey, hx, hy = (sel(k) for k in range(4))
    mu_h_y = mm[1][0] @ hx + mm[1][1] @ hy + mm[1][2] @ hz          # (mu H)_y on the Hy lattice
    mu_h_x = mm[0][0] @ hx + mm[0][1] @ hy + mm[0][2] @ hz
    eps_e_y = ee[1][0] @ ex + ee[1][1] @ ey + ee[1][2] @ ez
    eps_e_x = ee[0][0] @ ex + ee[0][1] @ ey + ee[0][2] @ ez
    m = sp.vstack([k0 * mu_h_y - 1j * d.dxf @ ez,
                   -k0 * mu_h_x - 1j * d.dyf @ ez,
                   -k0 * eps_e_y - 1j * d.dxb @ hz,
                   k0 * eps_e_x - 1j * d.dyb @ hz]).tocsr()
    m.eliminate_zeros()
    return Operators(k0=k0, m=m, ez_from_t=ez, hz_from_t=hz, w_ex=we["Ex"], w_ey=we["Ey"], n=n)
