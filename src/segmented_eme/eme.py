"""Segmented EME: cells of constant cross-section joined at interfaces that project each wave onto the modes of the
cell it enters (the default, 'project'), or by plain or polar-corrected mode matching for comparison.

All cells are solved on the same Yee grid, so the overlaps between neighbouring cells use the solver's own discrete
product (ModeSet.overlap), PML included in its stretched measure, and each cell's modes are biorthonormal to solver
precision. For media without z-x or z-y tensor elements, a backward mode is the forward one with Ht -> -Ht, and with
P[m, k] = <E_k^R, H_m^L>, Q[m, k] = <E_m^L, H_k^R>, tangential continuity at an interface gives (a, d in; b, c out)

    a + b = P (c + d),  a - b = Q (c - d)  ->  S21 = 2 (P + Q)^-1, S22 = -(P + Q)^-1 (P - Q), S11 = P S21 - I,
                                               S12 = P (S22 + I).

With complete bases P^T Q = I exactly, so O = (P + Q)/2 satisfies O^T O = I up to the square of the reflection. A
truncated basis breaks this, mostly through modes that enter or leave the M-mode window between neighbouring cells
(PML and edge modes): such a mode has no partner across the interface, and O gets a near-zero singular value.
Interface methods (D = (P - Q)/2):
- 'project' (default): project onto the right cell's modes, which are biorthonormal: S21 = O^T, S12 = O, and to first
  order in D, S11 = D O^T, S22 = -O^T D. No inversion, so it stays bounded when O is singular; reciprocal
  (S12 = S21^T); with complete bases it differs from mode matching by the square of the reflection
  (O^T O = I + D^T D). An unpaired mode's power leaves the basis (it is counted as missing), which is what truncation
  means physically.
- 'plain': the full mode-matching formulas above. Diverges where O is singular.
- 'polar': O replaced by its complex-orthogonal polar factor U = O (O^T O)^(-1/2), D kept. It repairs small defects
  in the biorthogonality of modes computed elsewhere (e.g. modes exported from another solver), but a
  complex-orthogonal matrix is not norm-bounded, and with a singular O it diverges too.

Tensors with z-x or z-y elements (x-cut LN at a general heading, full tensor) make forward and backward modes differ.
The cells then carry both (ModeSolver.solve(backward=True)), and the interfaces use the Lorentz-reciprocity form
{f, g} = <E_f, H_g> - <E_g, H_f>, under which a reciprocal guide's forward mode pairs only with its own backward
partner ({m+, n-} = -2 delta_mn) and never with forward modes. Projecting each wave onto the modes of the cell it
enters (forward waves onto the right cell's forward modes, backward waves onto the left cell's backward modes):

    S21[k, n] = {n^L+, k^R-} / -2,  S12 = S21^T,  S11 = (R_ff / -2) S21,  S22 = (R_bb^T / -2) S12,

with R_ff[n, k] = {n^L+, k^R+} and R_bb[n, k] = {n^L-, k^R-}. Without z-x / z-y elements this is the 'project'
interface below (S21 = O^T, S12 = O, S11 = D O^T; S22 = -D^T O, first-order equivalent to -O^T D).

Gyrotropic media (eps or mu not symmetric) are not reciprocal: the two directions have different indices, S12 is not
S21^T, and a mode's partner in {,} is not a backward mode of the same guide but its adjoint (ModeSet.adjoint). With F, B
a cell's forward and backward modes and F~, B~ their adjoints, the same projection reads

    S21 = {F^L, F~^R}^T / -2,  S12 = {B^R, B~^L}^T / -2,  S11 = {F^R, B~^L}^T S21 / -2,  S22 = {B^L, F~^R}^T S12 / -2.

In a reciprocal cell F~ = B and B~ = -F, which gives the form above; gyrotropic and reciprocal cells can be joined.

Power in a superposition a of a cell's modes is Re(a^T X a*), X = ModeSet.power_matrix(). Propagation multiplies mode n
by exp(i k0 n_eff L) (Im n_eff > 0 is loss).
"""
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import sqrtm

from .solver import ModeSet

SMatrix = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


@dataclass
class Cell:
    """What the cascade needs of one cell (its fields are not kept)."""
    length: float
    neff: np.ndarray
    te: np.ndarray
    pml: np.ndarray
    power: np.ndarray
    gram: np.ndarray
    info: dict = field(default_factory=dict)
    # Gyrotropic cells: the backward modes' own data (in reciprocal cells they share the forward modes').
    neff_b: Optional[np.ndarray] = None
    te_b: Optional[np.ndarray] = None
    pml_b: Optional[np.ndarray] = None
    power_b: Optional[np.ndarray] = None    # negative: the power flows backward

    @property
    def backward(self) -> dict:
        """neff_b, te_b, pml_b and power_b, from the forward modes in a reciprocal cell."""
        if self.neff_b is None:
            return dict(neff_b=self.neff, te_b=self.te, pml_b=self.pml, power_b=-self.power)
        return dict(neff_b=self.neff_b, te_b=self.te_b, pml_b=self.pml_b, power_b=self.power_b)

    @classmethod
    def from_modes(cls, modes: ModeSet, length: float, **info) -> "Cell":
        own = {}
        if modes.adjoint is not None and modes.backward is not None:
            b = modes.backward
            own = dict(neff_b=b.neff.copy(), te_b=b.te_fraction(), pml_b=b.pml_fraction(), power_b=b.power_matrix())
        return cls(length=length, neff=modes.neff.copy(), te=modes.te_fraction(), pml=modes.pml_fraction(),
                   power=modes.power_matrix(), gram=modes.gram(), info=dict(info), **own)


@dataclass
class Interface:
    p: np.ndarray                       # P[m, k] = <E_k^R, H_m^L>  (forward modes)
    q: np.ndarray                       # Q[m, k] = <E_m^L, H_k^R>
    r_fb: Optional[np.ndarray] = None   # {n^L+, k^R-}: set for cells without z-mirror symmetry
    r_ff: Optional[np.ndarray] = None   # {n^L+, k^R+}
    r_bb: Optional[np.ndarray] = None   # {n^L-, k^R-}
    # Next to a gyrotropic cell, r_fb = {F^L, F~^R}, r_ff = {F^R, B~^L}^T, r_bb = {B^L, F~^R}, and S12 needs its own:
    r_bf: Optional[np.ndarray] = None   # {B^R, B~^L}

    @property
    def general(self) -> bool:
        return self.r_fb is not None

    @classmethod
    def between(cls, left: ModeSet, right: ModeSet) -> "Interface":
        p, q = right.overlap(left).T, left.overlap(right)
        if not (left.info.get("reciprocal", True) and right.info.get("reciprocal", True)):
            if left.backward is None or right.backward is None:
                raise ValueError("gyrotropic cells, and cells next to them, need their backward modes "
                                 "(solve(backward=True))")
            to_forward = right.backward if right.adjoint is None else right.adjoint             # F~ of the right cell
            to_backward = ((lambda x: -x.reciprocity(left)) if left.backward.adjoint is None else      # {x, B~^L}
                           (lambda x: x.reciprocity(left.backward.adjoint)))
            return cls(p=p, q=q, r_fb=left.reciprocity(to_forward), r_ff=to_backward(right).T,
                       r_bb=left.backward.reciprocity(to_forward), r_bf=to_backward(right.backward))
        mirror = left.info.get("mirror_symmetric", True) and right.info.get("mirror_symmetric", True)
        if mirror:
            return cls(p=p, q=q)
        if left.backward is None or right.backward is None:
            raise ValueError("cells without z-mirror symmetry need their backward modes (solve(backward=True))")
        return cls(p=p, q=q, r_fb=left.reciprocity(right.backward), r_ff=left.reciprocity(right),
                   r_bb=left.backward.reciprocity(right.backward))


def polar_orthogonal(o: np.ndarray) -> np.ndarray:
    """U with o = U S, U^T U = I, S = (o^T o)^(1/2) (principal root)."""
    return o @ np.linalg.inv(sqrtm(o.T @ o))


def projection_smatrix(iface: Interface) -> SMatrix:
    """The 'project' interface (see the module docstring)."""
    if iface.general:
        s21 = iface.r_fb.T / -2
        s12 = s21.T if iface.r_bf is None else iface.r_bf.T / -2
        return (iface.r_ff / -2) @ s21, s12, s21, (iface.r_bb.T / -2) @ s12
    o, d = (iface.p + iface.q) / 2, (iface.p - iface.q) / 2
    return d @ o.T, o, o.T, -o.T @ d


def interface_blocks(iface: Interface, method: str) -> SMatrix:
    if method == "project":
        return projection_smatrix(iface)
    if iface.general:
        raise ValueError("cells without z-mirror symmetry support only the 'project' interface")
    return interface_smatrix(*interface_pq(iface, method))


def interface_pq(iface: Interface, method: str) -> Tuple[np.ndarray, np.ndarray]:
    p, q = iface.p, iface.q
    if method == "polar":
        o, d = (p + q) / 2, (p - q) / 2
        u = polar_orthogonal(o)
        p, q = u + d, u - d
    elif method != "plain":
        raise ValueError(f"unknown interface method {method!r}")
    return p, q


def interface_smatrix(p: np.ndarray, q: np.ndarray) -> SMatrix:
    eye = np.eye(p.shape[0])
    inv = np.linalg.inv(p + q)
    s21 = 2 * inv
    s22 = -inv @ (p - q)
    return p @ s21 - eye, p @ (s22 + eye), s21, s22


def propagation_smatrix(neff: np.ndarray, length: float, k0: float, neff_b: Optional[np.ndarray] = None) -> SMatrix:
    """neff_b: the backward modes' indices, where they differ from the forward ones (gyrotropic cells)."""
    t = np.diag(np.exp(1j * k0 * neff * length))
    z = np.zeros_like(t)
    return z, t if neff_b is None else np.diag(np.exp(1j * k0 * neff_b * length)), t, z


def star(a: SMatrix, b: SMatrix) -> SMatrix:
    """Redheffer star product: a then b."""
    a11, a12, a21, a22 = a
    b11, b12, b21, b22 = b
    eye = np.eye(a22.shape[0])
    f = np.linalg.inv(eye - b11 @ a22)
    g = np.linalg.inv(eye - a22 @ b11)
    return a11 + a12 @ f @ b11 @ a21, a12 @ f @ b12, b21 @ g @ a21, b22 + b21 @ g @ a22 @ b12


def cascade(cells: Sequence[Cell], interfaces: Sequence[Interface], wavelength: float, method: str = "project",
            reflections: bool = True) -> SMatrix:
    """S-matrix from the first cell's modes (at its left end) to the last cell's (at its right end).

    reflections=False drops every interface's reflection blocks (a forward-only cascade). Use it for smooth structures
    cut into equal cells: the staircase of small steps is a grating with Bragg orders at wavelength 2 n_eff L_cell / m,
    whose spurious back-reflection does not fall when the cell count doubles (the order doubles with it), although the
    smooth structure itself reflects almost nothing. The forward blocks are unchanged.
    """
    if len(interfaces) != len(cells) - 1:
        raise ValueError("need one interface between each pair of neighbouring cells")
    k0 = 2 * np.pi / wavelength
    s = propagation_smatrix(cells[0].neff, cells[0].length, k0, cells[0].neff_b)
    for iface, cell in zip(interfaces, cells[1:]):
        blocks = interface_blocks(iface, method)
        if not reflections:
            s11, s12, s21, s22 = blocks
            blocks = (np.zeros_like(s11), s12, s21, np.zeros_like(s22))
        s = star(s, blocks)
        s = star(s, propagation_smatrix(cell.neff, cell.length, k0, cell.neff_b))
    return s


def identify(cell: Cell, pml_max: float = 0.05) -> Tuple[int, int]:
    """Indices of TE0 and TM0: the highest-index TE-like and TM-like modes with little power in the PML."""
    ok = cell.pml < pml_max
    n = cell.neff.real
    te = [i for i in range(n.size) if ok[i] and cell.te[i] >= 0.5]
    tm = [i for i in range(n.size) if ok[i] and cell.te[i] < 0.5]
    return (max(te, key=lambda i: n[i]) if te else -1), (max(tm, key=lambda i: n[i]) if tm else -1)


def power(a: np.ndarray, x: np.ndarray) -> float:
    return float(np.real(a @ x @ np.conj(a)))


def budget(cells: Sequence[Cell], s: SMatrix, in_mode: Optional[int] = None, pml_max: float = 0.05
           ) -> Dict[str, float]:
    """Where power entering cell 0 in one mode (default TE0) ends up: transmitted into TE0 and TM0 of the last
    cell, into its other modes, reflected, and missing (radiation in Im n_eff, plus any interface leak)."""
    s11, _, s21, _ = s
    first, last = cells[0], cells[-1]
    if in_mode is None:
        in_mode = identify(first)[0]
    te0, tm0 = identify(last, pml_max)
    a = np.zeros(first.neff.size, complex)
    a[in_mode] = 1
    p_in = power(a, first.power)
    out = s21 @ a
    refl = s11 @ a
    transmitted = power(out, last.power) / p_in
    reflected = (power(refl, first.power) if first.power_b is None else -power(refl, first.power_b)) / p_in
    mode_power = np.abs(out) ** 2 * np.real(np.diag(last.power)) / p_in
    res = dict(transmitted=transmitted, reflected=reflected, missing=1 - transmitted - reflected,
               te0=float(mode_power[te0]) if te0 >= 0 else np.nan,
               tm0=float(mode_power[tm0]) if tm0 >= 0 else np.nan, s21_te0=complex(out[te0]) if te0 >= 0 else np.nan)
    res["others"] = transmitted - np.nansum([res["te0"], res["tm0"]])
    # Bound modes (little power in the PML) other than TE0 and TM0, and everything else: what a straight-port
    # decomposition into guided bands (Meep) sees as further bands and as missing power.
    bound = (last.pml < pml_max) & ~np.isin(np.arange(last.neff.size), [te0, tm0])
    res["bound_others"] = float(mode_power[bound].sum())
    res["radiated"] = 1 - reflected - np.nansum([res["te0"], res["tm0"]]) - res["bound_others"]
    return res


def te0_radiation(cells: Sequence[Cell], interfaces: Sequence[Interface], wavelength: float) -> float:
    """1 - exp(-2 k0 sum Im n_eff L) along TE0, followed from cell to cell by the largest overlap."""
    k0 = 2 * np.pi / wavelength
    idx = identify(cells[0])[0]
    total = cells[0].neff[idx].imag * cells[0].length
    for iface, cell in zip(interfaces, cells[1:]):
        idx = int(np.argmax(np.abs(iface.q[idx])))
        total += cell.neff[idx].imag * cell.length
    return float(1 - np.exp(-2 * k0 * total))


# Saving and loading runs. One .npz holds the cascade data of every wavelength of a run, stacked over wavelength:
# cell_length (n_cells); neff, te_fraction, pml_fraction (n_wl, n_cells, n_modes); power, gram
# (n_wl, n_cells, n_modes, n_modes); p, q and, for cells without mirror symmetry, r_fb, r_ff, r_bb
# (n_wl, n_cells - 1, n_modes, n_modes); cell_curvature and cell_heading if the cells carry them; settings (JSON). Runs
# with gyrotropic cells add r_bf and the backward modes' neff_b, te_b, pml_b and power_b.
_CELL_FIELDS = (("neff", "neff"), ("te_fraction", "te"), ("pml_fraction", "pml"), ("power", "power"), ("gram", "gram"))
_BACKWARD_FIELDS = ("neff_b", "te_b", "pml_b", "power_b")
_INTERFACE_FIELDS = ("p", "q", "r_fb", "r_ff", "r_bb", "r_bf")


def _stack(values):
    try:
        return np.array(values)
    except ValueError:                  # cells with different mode counts (a mode dropped by pairing)
        out = np.empty(len(values), dtype=object)
        out[:] = list(values)
        return out


def save_run(path, wavelengths: Sequence[float], runs: Sequence[Tuple[Sequence[Cell], Sequence[Interface]]],
             settings: Optional[dict] = None, **extra) -> None:
    """Save the cells and interfaces of one structure at several wavelengths; runs[i] belongs to wavelengths[i].
    Extra keyword arrays (e.g. budgets) are stored as given."""
    import json
    cells0 = runs[0][0]
    data = dict(wavelengths=np.asarray(wavelengths, float), cell_length=np.array([c.length for c in cells0]),
                settings=json.dumps(settings or {}))
    for key, attr in _CELL_FIELDS:
        data[key] = _stack([_stack([getattr(c, attr) for c in cells]) for cells, _ in runs])
    if any(c.neff_b is not None for cells, _ in runs for c in cells):
        for key in _BACKWARD_FIELDS:
            data[key] = _stack([_stack([c.backward[key] for c in cells]) for cells, _ in runs])
    for key in _INTERFACE_FIELDS:
        if any(getattr(i, key) is not None for _, ifaces in runs for i in ifaces):
            data[key] = _stack([_stack([getattr(i, key) for i in ifaces]) for _, ifaces in runs])
    for key in ("curvature", "heading"):
        if all(key in c.info for c in cells0):
            data[f"cell_{key}"] = np.array([c.info[key] for c in cells0])
    data.update(extra)
    np.savez(path, **data)


def load_run(path, index: int = 0) -> Tuple[List[Cell], List[Interface], float, dict]:
    """(cells, interfaces, wavelength, settings) of wavelength number `index` of a run saved by save_run."""
    import json
    with np.load(path, allow_pickle=True) as d:
        # Each d[key] reads and decompresses the whole array, so take every array once.
        lengths = d["cell_length"]
        info = [{key: float(d[f"cell_{key}"][k]) for key in ("curvature", "heading") if f"cell_{key}" in d.files}
                for k in range(lengths.size)]
        cell_data = {key: d[key][index] for key, _ in _CELL_FIELDS}
        back_data = {key: d[key][index] for key in _BACKWARD_FIELDS if key in d.files}
        iface_data = {key: d[key][index] for key in _INTERFACE_FIELDS if key in d.files}
        wavelength, settings = float(d["wavelengths"][index]), json.loads(str(d["settings"]))
    cells = [Cell(length=float(lengths[k]), **{attr: np.asarray(cell_data[key][k]) for key, attr in _CELL_FIELDS},
                  **{key: np.asarray(v[k]) for key, v in back_data.items()}, info=info[k]) for k in range(lengths.size)]
    ifaces = [Interface(**{key: (np.asarray(iface_data[key][k]) if key in iface_data and iface_data[key][k] is not None
                                 else None) for key in _INTERFACE_FIELDS}) for k in range(lengths.size - 1)]
    return cells, ifaces, wavelength, settings
