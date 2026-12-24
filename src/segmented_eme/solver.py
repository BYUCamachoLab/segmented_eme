"""omega -> beta mode solver on the 2D Yee grid: shift-invert Arnoldi (ARPACK) with a sparse LU factorization.

The factorization is Intel MKL's PARDISO (through pydiso) by default, or SciPy's SuperLU (factorization='superlu').
Both give the same modes to round-off (n_eff to ~1e-13; an EME cascade's S-parameters to ~1e-12 on the 20 nm mesh
and ~1e-8 on 10 nm, where near-degenerate PML modes make the eigenvectors less well determined, in our tests);
PARDISO's fill-reducing ordering leaves ~3.4x less fill in the bend cells, so it factorizes ~10x and solves ~1.5x
faster on one thread, and its solves use MKL's threads (set_threads). Without pydiso (it needs MKL, x86-64 only),
'pardiso' falls back to SuperLU with a warning.

    solver = ModeSolver(grid, eps, mu)                       # tensors sampled on the Yee lattices (smoothing.py)
    modes = solver.solve(wavelength=1.55, num_modes=10, n_guess=2.0)
    modes.neff, modes.fields["Ex"], modes.gram(), modes.overlap(other_modes)

Formulations (operators.py): '2N' solves beta^2 Et = P Q Et and needs tensors without z-x or z-y elements; '4N'
solves beta x = M x for any tensors; 'auto' picks 2N when it applies. Both give the same modes where both apply.

Modes are normalized with the discrete, unconjugated overlap <m, m> = sum(W_Ex Ex Hy - W_Ey Ey Hx) = 1 over the
whole grid, PML included, in its stretched measure; the sign makes the dominant transverse E component's sum real
positive. They are sorted by decreasing Re(n_eff). Im(n_eff) > 0 is loss.
"""
import warnings
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from .grid import COMPONENTS, Grid
from .operators import E_COMPONENTS, H_COMPONENTS, Operators, assemble, is_mirror_symmetric, is_reciprocal


@dataclass
class ModeSet:
    """Modes of one cross-section at one wavelength. fields[c] has shape (M, Nx, Ny) on component c's lattice."""
    grid: Grid
    wavelength: float
    neff: np.ndarray
    fields: Dict[str, np.ndarray]
    w_ex: np.ndarray            # stretched pixel areas of the Ex/Hy and Ey/Hx lattices (flattened)
    w_ey: np.ndarray
    direction: int = 1
    formulation: str = "2N"
    info: dict = field(default_factory=dict)
    backward: Optional["ModeSet"] = None     # the backward modes (direction -1), when solved with backward=True;
                                             # in a reciprocal guide backward[n] is the partner of mode n
    adjoint: Optional["ModeSet"] = None      # gyrotropic guides only: what projects onto these modes in place of
                                             # their backward partners, {m, adjoint_n} = -2 delta_mn

    @property
    def num_modes(self) -> int:
        return self.neff.size

    def _flat(self, c: str) -> np.ndarray:
        return self.fields[c].reshape(self.num_modes, -1)

    def overlap(self, other: "ModeSet") -> np.ndarray:
        """C[m, n] = <E_m (self), H_n (other)> = sum(W_Ex Ex_m Hy_n - W_Ey Ey_m Hx_n), unconjugated, stretched."""
        if other.grid.shape != self.grid.shape or other.wavelength != self.wavelength:
            raise ValueError("overlaps need modes on the same grid at the same wavelength")
        return (self._flat("Ex") * self.w_ex) @ other._flat("Hy").T - (self._flat("Ey") * self.w_ey) @ other._flat("Hx").T

    def reciprocity(self, other: "ModeSet") -> np.ndarray:
        """R[m, n] = {m, n} = <E_m, H_n> - <E_n, H_m> (self's m, other's n): the Lorentz-reciprocity form, under
        which a reciprocal guide's forward modes pair only with their own backward partners, {m+, n-} = -2 delta_mn
        here, and forward modes never pair with forward ones."""
        return self.overlap(other) - other.overlap(self).T

    def gram(self) -> np.ndarray:
        """<E_m, H_n> among this set's modes: the identity, to solver precision, for distinct n_eff."""
        return self.overlap(self)

    def power_matrix(self) -> np.ndarray:
        """X[m, n] = int (E_m x H_n*) . z dA with real areas: power in a superposition a is Re(a^T X a*)."""
        wx, wy = self.grid.weights("Ex"), self.grid.weights("Ey")
        return ((self._flat("Ex") * wx) @ np.conj(self._flat("Hy")).T
                - (self._flat("Ey") * wy) @ np.conj(self._flat("Hx")).T)

    def te_fraction(self) -> np.ndarray:
        """Share of |Et|^2 in Ex (the lateral component): ~1 for TE-like modes, ~0 for TM-like."""
        wx, wy = self.grid.weights("Ex"), self.grid.weights("Ey")
        ex = (np.abs(self._flat("Ex")) ** 2 * wx).sum(1)
        ey = (np.abs(self._flat("Ey")) ** 2 * wy).sum(1)
        return ex / (ex + ey)

    def pml_fraction(self) -> np.ndarray:
        """Share of |E|^2 (real areas) inside the PML layers."""
        tot = np.zeros(self.num_modes)
        pml = np.zeros(self.num_modes)
        for c in E_COMPONENTS:
            e2 = np.abs(self._flat(c)) ** 2 * self.grid.weights(c)
            tot += e2.sum(1)
            pml += (e2 * self.grid.pml_mask(c).ravel()).sum(1)
        return pml / tot

    def select(self, index) -> "ModeSet":
        index = np.atleast_1d(index)
        adjoint = None if self.adjoint is None else self.adjoint.select(index)
        # In a gyrotropic guide the backward modes are not partners of the forward ones: keep them all.
        back = self.backward if self.backward is None or adjoint is not None else self.backward.select(index)
        return ModeSet(self.grid, self.wavelength, self.neff[index], {c: f[index] for c, f in self.fields.items()},
                       self.w_ex, self.w_ey, self.direction, self.formulation, dict(self.info), back, adjoint)


def nested_dissection(nx: int, ny: int, sep: int = 2, leaf: int = 64) -> np.ndarray:
    """Node order (flattened i * ny + j) by geometric nested dissection of the nx x ny grid: recursively, the two
    halves of a box, then the `sep` grid lines that separate them. sep must cover the stencil's reach (2 for P Q)."""
    order = []
    stack = [(0, nx, 0, ny)]
    out_stack = []

    def emit(i0, i1, j0, j1):
        ii, jj = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing="ij")
        return (ii * ny + jj).ravel()

    def recurse(i0, i1, j0, j1):
        di, dj = i1 - i0, j1 - j0
        if di * dj <= leaf or (di <= 2 * sep + 1 and dj <= 2 * sep + 1):
            order.append(emit(i0, i1, j0, j1))
            return
        if di >= dj:
            m = i0 + (di - sep) // 2
            recurse(i0, m, j0, j1)
            recurse(m + sep, i1, j0, j1)
            order.append(emit(m, m + sep, j0, j1))
        else:
            m = j0 + (dj - sep) // 2
            recurse(i0, i1, j0, m)
            recurse(i0, i1, m + sep, j1)
            order.append(emit(i0, i1, m, m + sep))

    import sys
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit, 10000))
    try:
        recurse(0, nx, 0, ny)
    finally:
        sys.setrecursionlimit(limit)
    return np.concatenate(order)


def _unknown_order(grid_shape, blocks: int, sep: int) -> np.ndarray:
    """Permutation of the unknowns (component blocks of N) that interleaves the components of each node in the
    nested-dissection node order."""
    nodes = nested_dissection(*grid_shape, sep=sep)
    n = grid_shape[0] * grid_shape[1]
    return (nodes[:, None] + n * np.arange(blocks)[None, :]).ravel()


FACTORIZATIONS = ("pardiso", "superlu")
DEFAULT_FACTORIZATION = "pardiso"
_warned_no_pardiso = False


def pardiso_available() -> bool:
    """Whether MKL PARDISO (pydiso) can be imported."""
    try:
        import pydiso.mkl_solver  # noqa: F401
    except ImportError:
        return False
    return True


def set_threads(threads: int) -> None:
    """Threads for MKL (PARDISO's factorization and solves) in this process; no effect without pydiso. SuperLU and
    ARPACK's own work are single-threaded."""
    if pardiso_available():
        from pydiso.mkl_solver import set_mkl_pardiso_threads, set_mkl_threads
        set_mkl_threads(int(threads))
        set_mkl_pardiso_threads(int(threads))


class _SuperLUShiftInvert:
    """(A - sigma I)^-1 by SuperLU, optionally on a nested-dissection-permuted matrix."""

    name = "superlu"

    def __init__(self, a: sp.spmatrix, sigma: complex, ordering: str, grid_shape, sep: int):
        n = a.shape[0]
        shifted = (a - sigma * sp.identity(n, format="csr")).tocsr()
        if ordering == "nd":
            self.perm = _unknown_order(grid_shape, n // (grid_shape[0] * grid_shape[1]), sep)
            shifted = shifted[self.perm][:, self.perm]
            self.lu = spl.splu(shifted.tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0.1,
                               options=dict(SymmetricMode=True))
        else:
            self.perm = None
            self.lu = spl.splu(shifted.tocsc(), permc_spec=ordering)
        self.fill = self.lu.L.nnz + self.lu.U.nnz

    def solve(self, b: np.ndarray, trans: str = "N") -> np.ndarray:
        """(A - sigma I)^-1 b, or with trans='T' its transpose (the same factorization)."""
        if self.perm is None:
            return self.lu.solve(np.asarray(b, complex), trans=trans)
        x = np.empty_like(b, dtype=complex)
        x[self.perm] = self.lu.solve(np.asarray(b, complex)[self.perm], trans=trans)
        return x


_ShiftInvert = _SuperLUShiftInvert      # the name used before the PARDISO backend


class _PardisoShiftInvert:
    """(A - sigma I)^-1 by MKL PARDISO (complex unsymmetric, its own nested-dissection ordering)."""

    name = "pardiso"

    def __init__(self, a: sp.spmatrix, sigma: complex):
        from pydiso.mkl_solver import MatrixType, MKLPardisoSolver
        n = a.shape[0]
        shifted = (a - sigma * sp.identity(n, format="csr")).tocsr().astype(complex)
        shifted.sort_indices()
        self.solver = MKLPardisoSolver(shifted, matrix_type=MatrixType.COMPLEX_NONSYMMETRIC)
        self.fill = int(self.solver.nnz)
        self.perm = None

    def solve(self, b: np.ndarray, trans: str = "N") -> np.ndarray:
        """(A - sigma I)^-1 b, or with trans='T' its transpose (not the conjugate transpose)."""
        return self.solver.solve(np.ascontiguousarray(b, dtype=complex), transpose=(trans == "T"))


def _factorize(a: sp.spmatrix, sigma: complex, factorization: str, ordering: str, grid_shape, sep: int):
    global _warned_no_pardiso
    if factorization not in FACTORIZATIONS:
        raise ValueError(f"unknown factorization {factorization!r}; use one of {FACTORIZATIONS}")
    if factorization == "pardiso":
        if pardiso_available():
            return _PardisoShiftInvert(a, sigma)
        if not _warned_no_pardiso:
            warnings.warn("pydiso (MKL PARDISO) is not installed: using SuperLU", RuntimeWarning)
            _warned_no_pardiso = True
    return _SuperLUShiftInvert(a, sigma, ordering, grid_shape, sep)


def _shift_invert_eigs(a: sp.spmatrix, sigma: complex, k: int, tol: float, ncv: Optional[int], seed: int,
                       ordering: str, grid_shape, sep: int, factorization: str = DEFAULT_FACTORIZATION):
    """k eigenpairs of a nearest sigma by shift-invert Arnoldi with an explicit sparse factorization."""
    n = a.shape[0]
    inv = _factorize(a, sigma, factorization, ordering, grid_shape, sep)
    opinv = spl.LinearOperator((n, n), matvec=inv.solve, dtype=complex)
    v0 = np.random.default_rng(seed).standard_normal(n) + 0j
    vals, vecs = spl.eigs(a, k=k, sigma=sigma, OPinv=opinv, tol=tol, ncv=ncv, v0=v0, which="LM")
    return vals, vecs, inv


class ModeSolver:
    """Mode solver for one cross-section: eps on (Ex, Ey, Ez), mu on (Hx, Hy, Hz), each (Nx, Ny, 3, 3)."""

    def __init__(self, grid: Grid, eps: Dict[str, np.ndarray], mu: Optional[Dict[str, np.ndarray]] = None):
        self.grid = grid
        self.eps = {c: np.asarray(eps[c], complex) for c in E_COMPONENTS}
        self.mu = None if mu is None else {c: np.asarray(mu[c], complex) for c in H_COMPONENTS}
        for t in list(self.eps.values()) + list((self.mu or {}).values()):
            if t.shape != (*grid.shape, 3, 3):
                raise ValueError(f"tensor arrays must have shape {(*grid.shape, 3, 3)}, got {t.shape}")
        mu_full = self.mu or {c: np.broadcast_to(np.eye(3), (*grid.shape, 3, 3)) for c in H_COMPONENTS}
        self.mirror_symmetric = is_mirror_symmetric(self.eps, mu_full)
        self.reciprocal = is_reciprocal(self.eps) and is_reciprocal(mu_full)

    def operators(self, wavelength: float) -> Operators:
        return assemble(self.grid, self.eps, self.mu, wavelength)

    def solve(self, wavelength: float, num_modes: int, n_guess: float, *, direction: int = 1,
              formulation: str = "auto", tol: float = 1e-12, ncv: Optional[int] = None, seed: int = 0,
              ordering: str = "nd", ops: Optional[Operators] = None, backward: bool = False,
              factorization: str = DEFAULT_FACTORIZATION) -> ModeSet:
        """num_modes modes with n_eff nearest n_guess, propagating along +z (direction 1) or -z (-1).

        factorization: 'pardiso' (default; MKL PARDISO with its own ordering, SuperLU if pydiso is missing) or
        'superlu'. ordering applies to SuperLU only: 'nd' (geometric nested dissection, then SuperLU without column
        reordering) or a SuperLU permc_spec.

        backward=True also returns, as .backward, the backward modes. In reciprocal media (symmetric eps and mu) these are
        each mode's backward partner (same |beta|, propagating the other
        way), normalized to {m+, m-} = -2. Without z-x / z-y tensor elements it is the z-mirror image
        (Et, -Ez, -Ht, Hz). Otherwise it comes from the left eigenvectors y of M, computed with the same factorization
        transposed: for reciprocal media J M is symmetric (J the reciprocity form), so x = J^-1 y solves M x = -beta x.

        Gyrotropic media (tensors that are not symmetric): (J M(eps))^T = J M(eps^T), so J^-1 y is a backward mode of
        the guide with transposed tensors (its magnetization reversed), not of this one. It is still what a projection
        onto the forward modes needs, and is returned as .adjoint. The guide's own backward modes have other indices
        and come from a second solve, with their own .adjoint; .backward[n] is then not a partner of mode n. This takes
        two factorizations and four Arnoldi runs instead of one and two.
        """
        return self._solve(wavelength, num_modes, n_guess, direction, formulation, tol, ncv, seed, ordering,
                           ops or self.operators(wavelength), backward, factorization)

    def _solve(self, wavelength, num_modes, n_guess, direction, formulation, tol, ncv, seed, ordering, ops, backward,
               factorization, own_backward=True) -> ModeSet:
        if formulation == "auto":
            formulation = "2N" if self.mirror_symmetric and self.reciprocal else "4N"
        if formulation == "2N" and not self.mirror_symmetric:
            raise ValueError("the 2N formulation needs tensors without z-x and z-y elements; use '4N'")
        n, k0 = ops.n, ops.k0
        left = None
        if formulation == "2N":
            p, q = ops.p.tocsr(), ops.q.tocsr()
            a = (p @ q).tocsr()
            vals, vecs, inv = _shift_invert_eigs(a, (k0 * n_guess) ** 2, num_modes, tol, ncv, seed, ordering,
                                                 self.grid.shape, sep=2, factorization=factorization)
            beta = np.sqrt(vals.astype(complex))
            beta = np.where(beta.real < 0, -beta, beta) * direction
            et = vecs
            ht = (q @ et) / beta
            x = np.vstack([et, ht])
        elif formulation == "4N":
            sigma = direction * k0 * n_guess
            need_left = backward and not (self.mirror_symmetric and self.reciprocal)
            # With left eigenvectors to pair, spare modes let an unpairable one (a strongly damped PML mode at the
            # window's edge) drop out without changing the mode count.
            k_req = num_modes + (4 if need_left else 0)
            # Eliminating Ez and Hz couples points two cells apart, so separators are two lines wide here too.
            vals, x, inv = _shift_invert_eigs(ops.m, sigma, k_req, tol, ncv, seed, ordering, self.grid.shape,
                                              sep=2, factorization=factorization)
            beta = vals
            if need_left:
                left, paired, pairing = self._left_vectors(ops, inv, sigma, beta, x, tol, ncv, seed, extra=10)
                if np.count_nonzero(paired) < num_modes:
                    # ARPACK can skip eigenvalues of a strongly non-normal operator; retry with a wider window.
                    left, paired, pairing = self._left_vectors(ops, inv, sigma, beta, x, tol, ncv, seed + 7,
                                                                extra=30)
                keep = np.flatnonzero(paired)
                if keep.size < num_modes:
                    raise RuntimeError(f"only {keep.size} of {k_req} modes have a left eigenvector "
                                       f"(unpaired beta = {beta[~paired]})")
                if not paired.all():
                    warnings.warn(f"left out {np.count_nonzero(~paired)} mode(s) without a left eigenvector: beta = "
                                  f"{beta[~paired]}", RuntimeWarning)
                keep = keep[np.argsort(np.abs(beta[keep] - sigma), kind="stable")[:num_modes]]
                beta, x, left = beta[keep], x[:, keep], left[:, keep]
        else:
            raise ValueError(f"unknown formulation {formulation!r}")
        fwd, order = self._mode_set(ops, x, beta, direction, wavelength, formulation, n_guess, tol)
        fwd.info["mirror_symmetric"] = self.mirror_symmetric
        fwd.info["reciprocal"] = self.reciprocal
        fwd.info["factorization"] = inv.name
        if left is not None:
            fwd.info.update(pairing)
        if backward:
            if left is None:
                f = {c: v.copy() for c, v in fwd.fields.items()}
                for c in ("Ez", "Hx", "Hy"):
                    f[c] = -f[c]
                fwd.backward = ModeSet(self.grid, wavelength, fwd.neff.copy(), f, ops.w_ex, ops.w_ey, -direction,
                                       formulation, dict(fwd.info))
            elif self.reciprocal:
                fwd.backward = self._backward_set(ops, left[:, order], fwd, wavelength, formulation, direction)
            else:
                fwd.adjoint = self._backward_set(self._transposed_operators(wavelength), left[:, order], fwd, wavelength,
                                                 formulation, direction)
                if own_backward:
                    fwd.backward = self._solve(wavelength, num_modes, n_guess, -direction, formulation, tol, ncv, seed,
                                               ordering, ops, True, factorization, own_backward=False)
        return fwd

    def _transposed_operators(self, wavelength: float) -> Operators:
        """The operators of the guide with transposed tensors (a gyrotropic guide with its magnetization reversed)."""
        flip = lambda tensors: {c: np.swapaxes(t, -1, -2) for c, t in tensors.items()}              # noqa: E731
        return assemble(self.grid, flip(self.eps), None if self.mu is None else flip(self.mu), wavelength)

    def _left_vectors(self, ops: Operators, inv, sigma, beta, x, tol, ncv, seed, extra=10):
        """Left eigenvectors of M (columns) for the eigenvalues beta, from the transposed factorization, computed for
        k + extra eigenvalues nearest the shift and paired with the right eigenvectors x (columns).

        Pairing uses biorthogonality, y_i^T x_j = 0 for i != j: candidate i is accepted as mode j's partner if it
        dominates column j of the normalized overlap |Y^T X| (10x the next candidate) and its eigenvalue agrees to 1e-3
        relative, or if the eigenvalues agree to 1e-6. Eigenvalue distance alone is not enough: the two Arnoldi runs
        give a strongly damped PML mode's eigenvalue only to its condition number times the residual (~1e-5
        relative), and such modes come in clusters. Returns (vectors, paired mask, info).
        """
        from scipy.optimize import linear_sum_assignment
        n4 = ops.m.shape[0]
        k = beta.size
        opinv_t = spl.LinearOperator((n4, n4), matvec=lambda b: inv.solve(b, trans="T"), dtype=complex)
        v0 = np.random.default_rng(seed + 1).standard_normal(n4) + 0j
        extra = min(extra, n4 - k - 2)
        vals_t, vecs_t = spl.eigs(ops.m.T.tocsr(), k=k + extra, sigma=sigma, OPinv=opinv_t, tol=tol, ncv=ncv,
                                  v0=v0, which="LM")
        overlap = np.abs(vecs_t.T @ x)
        overlap /= np.linalg.norm(vecs_t, axis=0)[:, None] * np.linalg.norm(x, axis=0)[None, :]
        dist = np.abs(vals_t[:, None] - beta[None, :])
        rows, cols = linear_sum_assignment(-np.log(overlap + 1e-300))
        out = np.zeros((n4, k), complex)
        paired = np.zeros(k, bool)
        worst, weakest = 0.0, np.inf
        for i, j in zip(rows, cols):
            scale = max(abs(beta[j]), 1.0)
            others = np.delete(overlap[:, j], i)
            dominance = overlap[i, j] / max(others.max() if others.size else 0.0, 1e-300)
            if dist[i, j] <= 1e-6 * scale or (dominance >= 10 and dist[i, j] <= 1e-3 * scale):
                paired[j] = True
                out[:, j] = vecs_t[:, i]
                worst = max(worst, dist[i, j] / scale)
                weakest = min(weakest, dominance)
        return out, paired, dict(left_pairing_max_rel=worst, left_pairing_min_dominance=float(weakest),
                                 left_unpaired=int(np.count_nonzero(~paired)))

    def _backward_set(self, ops: Operators, y: np.ndarray, fwd: ModeSet, wavelength, formulation, direction):
        """x = J^-1 y, normalized to {m+, m-} = -2: the backward partners of the forward modes, or, for gyrotropic
        media, their adjoint (ops are then the transposed guide's, which give its Ez and Hz)."""
        n = ops.n
        wx, wy = ops.w_ex[:, None], ops.w_ey[:, None]
        yex, yey, yhx, yhy = y[:n], y[n:2 * n], y[2 * n:3 * n], y[3 * n:]
        # J = [[0, S], [-S^T, 0]], S = [[0, Wx], [-Wy, 0]]  ->  J^-1 y = (-S^-T yH, S^-1 yE).
        x = np.vstack([-yhy / wx, yhx / wy, -yey / wy, yex / wx])
        f = {"Ex": x[:n].T, "Ey": x[n:2 * n].T, "Hx": x[2 * n:3 * n].T, "Hy": x[3 * n:].T,
             "Ez": (ops.ez_from_t @ x).T, "Hz": (ops.hz_from_t @ x).T}
        shape = (fwd.num_modes, *self.grid.shape)
        back = ModeSet(self.grid, wavelength, fwd.neff.copy(), {c: v.reshape(shape) for c, v in f.items()},
                       ops.w_ex, ops.w_ey, -direction, formulation, dict(fwd.info))
        r = np.diag(fwd.reciprocity(back))
        scale = -2 / r
        for c in back.fields:
            back.fields[c] = back.fields[c] * scale[:, None, None]
        return back

    def _mode_set(self, ops: Operators, x: np.ndarray, beta: np.ndarray, direction: int, wavelength: float,
                  formulation: str, n_guess: float, tol: float):
        """Normalized, sorted ModeSet from eigenvectors x (columns over (Ex, Ey, Hx, Hy)); also the sort order."""
        n, k0 = ops.n, ops.k0
        num_modes = beta.size
        ez = ops.ez_from_t @ x
        hz = ops.hz_from_t @ x
        shape = (num_modes, *self.grid.shape)
        f = {"Ex": x[:n].T, "Ey": x[n:2 * n].T, "Hx": x[2 * n:3 * n].T, "Hy": x[3 * n:].T, "Ez": ez.T, "Hz": hz.T}
        # Normalize: <m, m> = 1, then fix the sign by the dominant transverse E component.
        norm = np.einsum("mp,p,mp->m", f["Ex"], ops.w_ex, f["Hy"]) - np.einsum("mp,p,mp->m", f["Ey"], ops.w_ey,
                                                                                 f["Hx"])
        scale = 1 / np.sqrt(norm.astype(complex))
        scale = np.where(scale.real < 0, -scale, scale)
        for c in f:
            f[c] = f[c] * scale[:, None]
        wx, wy = self.grid.weights("Ex"), self.grid.weights("Ey")
        ex2 = (np.abs(f["Ex"]) ** 2 * wx).sum(1)
        ey2 = (np.abs(f["Ey"]) ** 2 * wy).sum(1)
        dom = np.where(ex2 >= ey2, (f["Ex"] * wx).sum(1), (f["Ey"] * wy).sum(1))
        flip = np.where(dom.real < 0, -1.0, 1.0)
        for c in f:
            f[c] = f[c] * flip[:, None]
        neff = beta / k0 * direction
        order = np.argsort(-neff.real)
        fields = {c: f[c][order].reshape(shape) for c in COMPONENTS}
        return ModeSet(self.grid, wavelength, neff[order], fields, ops.w_ex, ops.w_ey, direction, formulation,
                       info=dict(n_guess=n_guess, tol=tol)), order


def sample_function(grid: Grid, fn, components=E_COMPONENTS) -> Dict[str, np.ndarray]:
    """Tensors at each component's lattice points from fn(x, y) -> (..., 3, 3), without smoothing."""
    out = {}
    for c in components:
        xs, ys = grid.mesh(c)
        out[c] = np.broadcast_to(np.asarray(fn(xs, ys), complex), (*grid.shape, 3, 3)).copy()
    return out
