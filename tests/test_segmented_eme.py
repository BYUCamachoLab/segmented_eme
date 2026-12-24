"""Tests for segmented_eme, the Yee-grid omega -> beta mode solver and EME.

Each test checks against an exact answer: the discrete dispersion of a homogeneous box, plane waves in an anisotropic
medium, exact symmetry of the weighted operators, biorthogonality of the computed modes, and agreement of the 2N and
4N formulations. The grids are small (well under a second per test), so these run without the ``sim`` marker.

    python -m pytest tests
"""
import numpy as np
import pytest
import scipy.sparse as sp

from segmented_eme import Axis, Grid, ModeSolver, sample_function, uniform_axis
from segmented_eme import operators as op
from segmented_eme.grid import PMLSpec
from segmented_eme import eme, smoothing
from segmented_eme.geometry import CrossSection, DispersiveMaterial, Material
from segmented_eme.dispersion import Lorentzian, Sellmeier, TableFit
from scipy.optimize import brentq
from shapely.geometry import box as shapely_box

WL = 1.55
K0 = 2 * np.pi / WL


def iso(value):
    return lambda x, y: np.asarray(value) * np.eye(3) * np.ones(np.shape(x))[..., None, None]


def box_grid(n=12, step=0.1, periodic=False):
    ax = Axis(step * np.arange(n + 1), periodic=periodic)
    ay = Axis(step * np.arange(n + 1) * 0.83, periodic=periodic)
    return Grid(ax, ay)


def ridge_tensors(grid, n_core=2.0, n_clad=1.45, half_width=0.5, half_height=0.25):
    def fn(x, y):
        inside = (np.abs(x) < half_width) & (np.abs(y) < half_height)
        return np.where(inside, n_core ** 2, n_clad ** 2)[..., None, None] * np.eye(3)
    return sample_function(grid, fn)


def pml_grid(step=0.05, size=2.0, pml=0.5):
    spec = dict(reflection=1e-8, n_ref=1.45)
    return Grid(uniform_axis(-size / 2, size / 2, step, pml=pml, pml_spec=spec),
                uniform_axis(-size / 2, size / 2, step * 0.8, pml=pml, pml_spec=spec))


def test_backward_is_weighted_adjoint_of_forward():
    ax = Axis(np.cumsum(np.r_[0, np.linspace(0.05, 0.12, 15)]), pml_lo=PMLSpec(0.3), pml_hi=PMLSpec(0.3))
    f = op.forward_1d(ax, K0)
    b = op.backward_1d(ax, K0)
    wi = ax.integer_spacing() * ax.stretch(ax.integer, K0)
    wh = ax.half_spacing() * ax.stretch(ax.half, K0)
    lhs = sp.diags(wi) @ b
    rhs = -(sp.diags(wh) @ f).T
    assert abs(lhs - rhs).max() < 1e-12


def test_homogeneous_box_matches_discrete_dispersion():
    """In a uniform box (PMC half a cell below b[0], PEC at b[N]) every mode has beta^2 = k0^2 eps - kx^2 - ky^2
    with kx = (2/h) sin(qh/2), q = (m + 1/2) pi / ((N + 1/2) h)."""
    grid = box_grid()
    eps = 4.0
    solver = ModeSolver(grid, sample_function(grid, iso(eps)))
    modes = solver.solve(WL, num_modes=8, n_guess=1.9)

    def kappa(axis):
        h = axis.half_spacing()[0]
        q = (np.arange(axis.n) + 0.5) * np.pi / ((axis.n + 0.5) * h)
        return (2 / h * np.sin(q * h / 2)) ** 2

    allowed = (K0 ** 2 * eps - kappa(grid.x)[:, None] - kappa(grid.y)[None, :]).ravel()
    beta2 = (modes.neff * K0) ** 2
    err = np.min(np.abs(beta2[:, None] - allowed[None, :]), axis=1) / (K0 ** 2 * eps)
    assert err.max() < 1e-10


def test_weighted_operators_are_symmetric_with_pml_and_off_diagonals():
    grid = pml_grid(step=0.1)
    t = ridge_tensors(grid)
    for c in t:   # add a transverse off-diagonal everywhere, as smoothing at a sloped sidewall would
        t[c] = t[c].copy()
        t[c][..., 0, 1] = t[c][..., 1, 0] = 0.1 + 0.02j
    ops = ModeSolver(grid, t).operators(WL)
    n = ops.n
    sigma = sp.bmat([[None, sp.diags(ops.w_ex)], [-sp.diags(ops.w_ey), None]])   # rows Ex, Ey; columns Hx, Hy
    sq = (sigma @ ops.q).tocsr()
    sp_ = (sigma.T @ ops.p).tocsr()
    for mat in (sq, sp_):
        assert abs(mat - mat.T).max() / abs(mat).max() < 1e-12
    assert ops.m[:2 * n, :2 * n].nnz == 0 and ops.m[2 * n:, 2 * n:].nnz == 0


def test_modes_are_biorthogonal_with_pml():
    grid = pml_grid()
    solver = ModeSolver(grid, ridge_tensors(grid))
    modes = solver.solve(WL, num_modes=6, n_guess=1.9)
    g = modes.gram()
    assert np.abs(g - np.eye(6)).max() < 1e-8
    assert modes.te_fraction()[0] > 0.9          # the fundamental mode of a wide ridge is TE-like


def test_2n_and_4n_agree():
    grid = pml_grid(step=0.08)
    solver = ModeSolver(grid, ridge_tensors(grid))
    a = solver.solve(WL, num_modes=4, n_guess=1.9, formulation="2N")
    b = solver.solve(WL, num_modes=4, n_guess=1.9, formulation="4N")
    assert np.abs(a.neff - b.neff).max() < 1e-10
    overlap = np.abs(a.overlap(b))
    assert np.abs(np.diag(overlap) - 1).max() < 1e-8


def test_anisotropic_plane_waves_with_longitudinal_coupling():
    """Homogeneous medium with eps_xz != 0 on a 1 x 1 periodic grid (fields constant in x and y): the waves along z
    have beta = k0 sqrt(eps_xx - eps_xz^2 / eps_zz) (E in the x-z plane) and k0 sqrt(eps_yy)."""
    grid = box_grid(n=1, periodic=True)
    exx, eyy, ezz, exz = 4.6, 4.8, 4.5, 0.13
    tensor = np.array([[exx, 0, exz], [0, eyy, 0], [exz, 0, ezz]])
    solver = ModeSolver(grid, sample_function(grid, lambda x, y: tensor * np.ones(np.shape(x))[..., None, None]))
    assert not solver.mirror_symmetric
    modes = solver.solve(WL, num_modes=2, n_guess=2.1, formulation="4N", ncv=4)
    expected = np.sort([np.sqrt(exx - exz ** 2 / ezz), np.sqrt(eyy)])[::-1]
    assert np.abs(modes.neff - expected).max() < 1e-12
    back = solver.solve(WL, num_modes=2, n_guess=2.1, formulation="4N", direction=-1, ncv=4)
    assert np.abs(back.neff - expected).max() < 1e-12


def test_tau_round_trip_and_isotropic_limit():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((5, 3, 3)) + 0.1j * rng.standard_normal((5, 3, 3))
    e = a @ np.swapaxes(a, 1, 2) + 4 * np.eye(3)
    assert np.abs(smoothing.tau_inverse(smoothing.tau(e)) - e).max() < 1e-12
    # Two isotropic media, half and half: harmonic mean along the normal, arithmetic along the interface.
    t = 0.5 * smoothing.tau(2.0 * np.eye(3)) + 0.5 * smoothing.tau(4.0 * np.eye(3))
    eff = smoothing.tau_inverse(t)
    assert np.allclose(np.diag(eff), [1 / (0.5 / 2 + 0.5 / 4), 3.0, 3.0])


def slab_neff(n1, n2, d, polarization, k=K0):
    """Fundamental (even) mode of a symmetric slab: 'TE' has E along the interfaces, 'TM' normal to them."""
    def f(n):
        kap, gam = k * np.sqrt(n1 ** 2 - n ** 2), k * np.sqrt(n ** 2 - n2 ** 2)
        ratio = 1.0 if polarization == "TE" else (n1 / n2) ** 2
        return kap * np.tan(kap * d / 2) - ratio * gam
    upper = min(n1 - 1e-12, np.sqrt(n1 ** 2 - (np.pi / (k * d)) ** 2) if k * d * np.sqrt(n1 ** 2 - n2 ** 2) > np.pi else n1 - 1e-12)
    return brentq(f, n2 + 1e-12, upper)


def slab_errors(step, smooth, n1=2.2, n2=1.45, half=0.2137):
    """|n_eff - exact| for the TE and TM fundamental modes of a slab (layers along x, interfaces off the grid)."""
    grid = Grid(Axis(np.array([0.0, 1.0]), periodic=True), uniform_axis(-3, 3, step))
    core, clad = Material.isotropic(n1), Material.isotropic(n2)
    xs = CrossSection(clad).add(shapely_box(-10, -half, 10, half), core)
    eps = smoothing.sample(xs, grid, smoothing=smooth)
    modes = ModeSolver(grid, eps).solve(WL, num_modes=4, n_guess=n1 - 0.05)
    te = modes.te_fraction()
    n_te = modes.neff[te > 0.5][0].real
    n_tm = modes.neff[te < 0.5][0].real
    return abs(n_te - slab_neff(n1, n2, 2 * half, "TE")), abs(n_tm - slab_neff(n1, n2, 2 * half, "TM"))


def test_slab_with_interfaces_on_grid_lines_converges_at_second_order():
    """Interfaces on cell boundaries (as graded_axis snaps them): a fixed error coefficient, clean h^2."""
    errs = np.array([slab_errors(h, True, half=0.2) for h in (0.04, 0.02, 0.01)])
    order = np.log2(errs[:-1] / errs[1:])
    assert np.all((order > 1.9) & (order < 2.1)), (errs, order)


def test_slab_off_grid_smoothing_is_second_order_staircase_first():
    """Interfaces cutting cells: smoothing leaves an h^2 error whose coefficient oscillates with the interface's
    place in the pixel (the first moment of eps in the pixel is not captured), so fit the slope over many steps."""
    steps = np.array([0.05, 0.04, 0.032, 0.025, 0.02, 0.016, 0.0125, 0.01, 0.008, 0.00625])

    def slope(errors):
        worst = np.maximum.accumulate(errors[::-1])[::-1]       # envelope: worst error at this step or finer
        return np.polyfit(np.log(steps), np.log(worst), 1)[0]

    smooth = np.array([slab_errors(h, True) for h in steps])
    stair = np.array([slab_errors(h, False) for h in steps])
    for k in range(2):
        assert slope(smooth[:, k]) > 1.7, smooth[:, k]
        assert stair[-4:, k].max() > 10 * smooth[-4:, k].max(), (stair[:, k], smooth[:, k])
    assert smooth[-1].max() < 3e-5


def test_eme_of_identical_cells_is_pure_propagation():
    """Cells with the same cross-section: S21 = diag(exp(i k0 n_eff L)), no reflection, for both interfaces."""
    grid = pml_grid(step=0.08)
    modes = ModeSolver(grid, ridge_tensors(grid)).solve(WL, num_modes=6, n_guess=1.9)
    lengths = [1.0, 2.5, 0.7]
    cells = [eme.Cell.from_modes(modes, length) for length in lengths]
    ifaces = [eme.Interface.between(modes, modes) for _ in lengths[1:]]
    expected = np.diag(np.exp(1j * K0 * modes.neff * sum(lengths)))
    for method in ("plain", "polar"):
        s11, _, s21, _ = eme.cascade(cells, ifaces, WL, method)
        assert np.abs(s21 - expected).max() < 1e-9
        assert np.abs(s11).max() < 1e-9
    b = eme.budget(cells, eme.cascade(cells, ifaces, WL))
    kept = np.exp(-2 * K0 * modes.neff[eme.identify(cells[0])[0]].imag * sum(lengths))   # the mode's own PML loss
    assert abs(b["te0"] - kept) < 1e-9 and abs(b["missing"] - (1 - kept)) < 1e-9
    assert abs(eme.te0_radiation(cells, ifaces, WL) - (1 - kept)) < 1e-12


def anisotropic_ridge_tensors(grid, exz=0.13):
    """A ridge of a tensor with a z-x element (as x-cut LN at a general heading), in an isotropic cladding."""
    core = np.array([[4.5, 0, exz], [0, 4.8, 0], [exz, 0, 4.6]])

    def fn(x, y):
        inside = ((np.abs(x) < 0.5) & (np.abs(y) < 0.25))[..., None, None]
        return np.where(inside, core, 2.1 * np.eye(3))
    return sample_function(grid, fn)


def reciprocity_matrix(ops):
    n = ops.n
    sigma = sp.bmat([[None, sp.diags(ops.w_ex)], [-sp.diags(ops.w_ey), None]])
    return sp.bmat([[None, sigma], [-sigma.T, None]]).tocsr()


def test_plane_waves_in_a_medium_with_all_six_tensor_elements():
    """Homogeneous medium, fields constant in x and y: eliminating Ez leaves n^2 Et = (eps_tt - eps_tz eps_zt / eps_zz)
    Et, a 2 x 2 symmetric problem that mixes Ex and Ey."""
    grid = box_grid(n=1, periodic=True)
    tensor = np.array([[3.10, 0.12, 0.08], [0.12, 3.25, -0.15], [0.08, -0.15, 3.02]])
    solver = ModeSolver(grid, sample_function(grid, lambda x, y: tensor * np.ones(np.shape(x))[..., None, None]))
    modes = solver.solve(WL, num_modes=2, n_guess=1.9, formulation="4N", ncv=4)
    schur = tensor[:2, :2] - np.outer(tensor[:2, 2], tensor[2, :2]) / tensor[2, 2]
    assert np.abs(modes.neff - np.sqrt(np.linalg.eigvalsh(schur))[::-1]).max() < 1e-12


def test_gyrotropic_media():
    """A Hermitian, non-symmetric tensor: exact bulk indices; the forward modes' adjoint are the backward modes of the
    guide with the tensors transposed (magnetization reversed), and .backward are this guide's own."""
    tensor = np.array([[3.10, 0.12 + 0.2j, 0.08 - 0.1j], [0.12 - 0.2j, 3.25, -0.15 + 0.15j],
                       [0.08 + 0.1j, -0.15 - 0.15j, 3.02]])
    grid = box_grid(n=1, periodic=True)
    solver = ModeSolver(grid, sample_function(grid, lambda x, y: tensor * np.ones(np.shape(x))[..., None, None]))
    assert not solver.reciprocal
    modes = solver.solve(WL, num_modes=2, n_guess=1.8, formulation="4N", ncv=4)
    schur = tensor[:2, :2] - np.outer(tensor[:2, 2], tensor[2, :2]) / tensor[2, 2]
    assert np.abs(modes.neff - np.sqrt(np.linalg.eigvalsh(schur))[::-1]).max() < 1e-12

    def ridge(x, y, sign=1):
        t = np.array([[4.8, 0.05, 0.1], [0.05, 4.6, 0.02], [0.1, 0.02, 4.7]], complex)
        t += sign * 1j * np.array([[0, 0.05, -0.2], [-0.05, 0, 0.15], [0.2, -0.15, 0]])
        inside = (np.abs(x) < 0.5) & (y > -0.25) & (y < 0.25)
        clad = np.where(y < -0.25, 1.45 ** 2, 1.0)[..., None, None] * np.eye(3)      # asymmetric, so n+ != n-
        return np.where(inside[..., None, None], t, clad)
    grid = pml_grid(step=0.1)
    solver = ModeSolver(grid, sample_function(grid, ridge))
    fwd = solver.solve(WL, num_modes=2, n_guess=1.9, backward=True)
    assert np.abs(fwd.reciprocity(fwd.adjoint) + 2 * np.eye(2)).max() < 1e-8
    assert np.abs(fwd.backward.reciprocity(fwd.backward.adjoint) + 2 * np.eye(2)).max() < 1e-8
    own = solver.solve(WL, num_modes=2, n_guess=1.9, direction=-1)
    reversed_ = ModeSolver(grid, sample_function(grid, lambda x, y: ridge(x, y, -1))).solve(
        WL, num_modes=2, n_guess=1.9, direction=-1)
    assert np.abs(reversed_.neff - fwd.neff).max() < 1e-9
    for c in ("Ex", "Ez", "Hz"):                       # the same modes up to a factor, longitudinal components included
        for a, b in zip(fwd.adjoint.fields[c], reversed_.fields[c]):
            assert abs(np.vdot(a, b)) / np.linalg.norm(a) / np.linalg.norm(b) > 1 - 1e-9
    assert np.abs(own.neff - fwd.backward.neff).max() < 1e-9
    assert np.abs(own.neff - fwd.neff).max() > 1e-4


def gyrotropic_stack(gyrations=(1, 1, 1), separate=False):
    """Three cells of a ridge, the middle one wider, with the given gyrations (1: a strong one), and their S-matrix.
    separate solves the backward modes on their own even where the tensors are symmetric."""
    grid = pml_grid(step=0.1)
    sets = []
    for width, g in zip((0.50, 0.55, 0.50), gyrations):
        def tensors(x, y):
            t = np.array([[4.8, 0.05, 0.1], [0.05, 4.6, 0.02], [0.1, 0.02, 4.7]], complex)
            t += g * 1j * np.array([[0, 0.05, -0.2], [-0.05, 0, 0.15], [0.2, -0.15, 0]])
            inside = (np.abs(x) < width) & (y > -0.25) & (y < 0.25)
            return np.where(inside[..., None, None], t, np.where(y < -0.25, 1.45 ** 2, 1.0)[..., None, None] * np.eye(3))
        solver = ModeSolver(grid, sample_function(grid, tensors))
        solver.reciprocal = solver.reciprocal and not separate
        sets.append(solver.solve(WL, 6, 1.9, backward=True))
    cells = [eme.Cell.from_modes(m, 1.0 + k) for k, m in enumerate(sets)]
    ifaces = [eme.Interface.between(a, b) for a, b in zip(sets, sets[1:])]
    return cells, ifaces, eme.cascade(cells, ifaces, WL)


def invariants(s):
    """Quantities of an S-matrix between equal ports that do not depend on how the modes are normalized: the diagonals of
    the transmission blocks, and a product of the two reflections."""
    return np.concatenate([np.diag(s[2])[:2], np.diag(s[1])[:2], [s[0][0, 0] * s[3][0, 0]]])


def test_gyrotropic_interfaces_reduce_to_the_reciprocal_ones():
    """The same symmetric cells, with their backward modes from the left eigenvectors and from their own solve."""
    cells, ifaces, s = gyrotropic_stack((0, 0, 0))
    assert cells[0].neff_b is None and ifaces[0].r_bf is None
    own_cells, own_ifaces, own = gyrotropic_stack((0, 0, 0), separate=True)
    assert own_cells[0].neff_b is not None and own_ifaces[0].r_bf is not None
    assert np.abs(invariants(own) - invariants(s)).max() < 1e-9
    assert np.abs(own[2] - s[2]).max() < 1e-9                             # S21 involves the forward modes' scaling only


def test_gyrotropic_cascade_reverses_with_the_magnetization(tmp_path):
    """Forward transmission through a magnetized stack equals backward transmission through the stack with the
    magnetization reversed, but not backward transmission through the same stack. It is exact without the reflections,
    whose first-order blocks break it slightly, as they break S12 = S21^T of a reciprocal cascade."""
    cells, ifaces, s = gyrotropic_stack()
    cells_r, ifaces_r, r = gyrotropic_stack((-1, -1, -1))
    fwd, fwd_r = (eme.cascade(c, i, WL, reflections=False) for c, i in ((cells, ifaces), (cells_r, ifaces_r)))
    assert np.abs(np.diag(fwd[2])[:2] - np.diag(fwd_r[1])[:2]).max() < 1e-11
    assert np.abs(np.diag(fwd[1])[:2] - np.diag(fwd_r[2])[:2]).max() < 1e-11
    assert np.abs(np.diag(s[2])[:2] - np.diag(r[1])[:2]).max() < 1e-5
    assert np.abs(np.diag(s[2])[:2] - np.diag(s[1])[:2]).max() > 1e-3
    eme.save_run(tmp_path / "gyro.npz", [WL], [(cells, ifaces)])
    for a, b in zip(s, eme.cascade(*eme.load_run(tmp_path / "gyro.npz")[:3])):
        assert np.array_equal(a, b)


def test_gyrotropic_cells_join_reciprocal_ones(tmp_path):
    cells, ifaces, s = gyrotropic_stack((0, 1, 0))
    assert cells[0].neff_b is None and cells[1].neff_b is not None and ifaces[0].r_bf is not None
    cells_r, ifaces_r, _ = gyrotropic_stack((0, -1, 0))
    fwd, fwd_r = (eme.cascade(c, i, WL, reflections=False) for c, i in ((cells, ifaces), (cells_r, ifaces_r)))
    assert np.abs(np.diag(fwd[2])[:2] - np.diag(fwd_r[1])[:2]).max() < 1e-11
    _, _, own = gyrotropic_stack((0, 1, 0), separate=True)
    assert np.abs(invariants(own) - invariants(s)).max() < 1e-9
    eme.save_run(tmp_path / "mixed.npz", [WL], [(cells, ifaces)])
    for a, b in zip(s, eme.cascade(*eme.load_run(tmp_path / "mixed.npz")[:3])):
        assert np.array_equal(a, b)


def test_reciprocity_form_makes_jm_symmetric_for_general_tensors():
    grid = pml_grid(step=0.1)
    solver = ModeSolver(grid, anisotropic_ridge_tensors(grid))
    assert not solver.mirror_symmetric
    ops = solver.operators(WL)
    jm = (reciprocity_matrix(ops) @ ops.m).tocsr()
    assert abs(jm - jm.T).max() / abs(jm).max() < 1e-12


def test_backward_modes_from_left_eigenvectors():
    grid = pml_grid(step=0.08)
    solver = ModeSolver(grid, anisotropic_ridge_tensors(grid))
    fwd = solver.solve(WL, num_modes=5, n_guess=1.9, backward=True)
    back = fwd.backward
    r = fwd.reciprocity(back)
    assert np.abs(r - (-2) * np.eye(5)).max() < 1e-8                 # {m+, n-} = -2 delta_mn
    assert np.abs(fwd.reciprocity(fwd)).max() < 1e-8                 # forward modes never pair
    direct = solver.solve(WL, num_modes=5, n_guess=1.9, direction=-1)
    assert np.abs(direct.neff - back.neff).max() < 1e-10            # reciprocity: same |beta|
    # The same fields as a direct backward solve, up to scale (collinear): <b, d>^2 = <b, b> <d, d>.
    bd, db = np.diag(back.overlap(direct)), np.diag(direct.overlap(back))
    c = np.abs(bd * db) / np.abs(np.diag(back.overlap(back)) * np.diag(direct.overlap(direct)))
    assert np.abs(c - 1).max() < 1e-6
    # Without the z-x element the left-vector route is not used; the mirror image is exact there.
    mirror = ModeSolver(grid, ridge_tensors(grid)).solve(WL, num_modes=4, n_guess=1.9, backward=True)
    assert np.abs(mirror.reciprocity(mirror.backward) + 2 * np.eye(4)).max() < 1e-8


def test_general_interfaces_identical_cells_and_mirror_limit():
    grid = pml_grid(step=0.08)
    solver = ModeSolver(grid, anisotropic_ridge_tensors(grid))
    modes = solver.solve(WL, num_modes=5, n_guess=1.9, backward=True)
    cells = [eme.Cell.from_modes(modes, 1.5), eme.Cell.from_modes(modes, 2.0)]
    iface = eme.Interface.between(modes, modes)
    assert iface.general
    s11, s12, s21, s22 = eme.cascade(cells, [iface], WL)
    assert np.abs(s21 - np.diag(np.exp(1j * K0 * modes.neff * 3.5))).max() < 1e-9
    assert np.abs(s11).max() < 1e-9 and np.abs(s12 - s21.T).max() < 1e-12
    # Mirror-symmetric cells of different widths: the general formulas give the P/Q projection (S11 to first order).
    a = ModeSolver(grid, ridge_tensors(grid)).solve(WL, num_modes=5, n_guess=1.9, backward=True)
    b = ModeSolver(grid, ridge_tensors(grid, half_width=0.55)).solve(WL, num_modes=5, n_guess=1.9, backward=True)
    pq = eme.Interface.between(a, b)
    gen = eme.Interface(p=pq.p, q=pq.q, r_fb=a.reciprocity(b.backward), r_ff=a.reciprocity(b),
                        r_bb=a.backward.reciprocity(b.backward))
    x, y = eme.projection_smatrix(pq), eme.projection_smatrix(gen)
    for k in range(3):
        assert np.abs(x[k] - y[k]).max() < 1e-10


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


def sellmeier_index(wl):
    """A smooth LN-like index (one UV and one IR term) for the dispersion tests."""
    w2 = np.square(wl)
    return np.sqrt(1 + 2.98 * w2 / (w2 - 0.0205) + 8.95 * w2 / (w2 - 416.0))


def test_dispersive_cross_section_is_sampled_at_its_wavelength():
    """CrossSection.at maps each dispersive material to one Material (regions still merge), and sampling a dispersive
    slab at a wavelength gives exactly the constant slab with that wavelength's index."""
    core = DispersiveMaterial.isotropic(sellmeier_index, "core")
    clad = Material.isotropic(1.45, "clad")
    xs = CrossSection(clad).add(shapely_box(-10, -0.3, 10, 0.0), core).add(shapely_box(-0.5, 0.0, 0.5, 0.3), core)
    assert xs.dispersive and not CrossSection(clad).dispersive
    assert CrossSection(clad).at(1.5).background is clad
    at = xs.at(1.5)
    assert at.shapes[0][1] is at.shapes[1][1] and at.background is clad and not at.dispersive
    assert len(at.regions((-2, -2, 2, 2))) == 2
    grid = Grid(Axis(np.array([0.0, 1.0]), periodic=True), uniform_axis(-1, 1, 0.05))
    slab = CrossSection(clad).add(shapely_box(-10, -0.2, 10, 0.2), core)
    with pytest.raises(ValueError):
        smoothing.sample(slab, grid)
    for wl in (1.5, 1.6):
        const = CrossSection(clad).add(shapely_box(-10, -0.2, 10, 0.2), Material.isotropic(sellmeier_index(wl)))
        disp_eps, _ = smoothing.sample_eps_mu(slab, grid, wavelength=wl)
        const_eps, _ = smoothing.sample_eps_mu(const, grid)
        for c in disp_eps:
            assert np.array_equal(disp_eps[c], const_eps[c])


def test_dispersive_slab_modes_follow_the_index_at_each_wavelength():
    """A dispersive core gives exactly the modes of a constant core with its index at each wavelength, and those are
    the exact slab modes at that wavelength to the grid's error (~4e-5 here; the index moves the mode ~20x more
    between the two wavelengths)."""
    core = DispersiveMaterial.isotropic(sellmeier_index, "core")
    clad = Material.isotropic(1.45)
    slab = CrossSection(clad).add(shapely_box(-10, -0.2, 10, 0.2), core)
    grid = Grid(Axis(np.array([0.0, 1.0]), periodic=True), uniform_axis(-3, 3, 0.01))

    def te0(xs, wl, n_guess):
        modes = ModeSolver(grid, smoothing.sample(xs, grid, wavelength=wl)).solve(wl, num_modes=4, n_guess=n_guess)
        return modes.neff[modes.te_fraction() > 0.5][0].real

    for wl in (1.5, 1.6):
        n1 = sellmeier_index(wl)
        const = CrossSection(clad).add(shapely_box(-10, -0.2, 10, 0.2), Material.isotropic(n1))
        n_disp, n_const = te0(slab, wl, n1 - 0.05), te0(const, wl, n1 - 0.05)
        assert abs(n_disp - n_const) < 1e-12
        assert abs(n_disp - slab_neff(n1, 1.45, 0.4, "TE", k=2 * np.pi / wl)) < 1e-4


def test_table_fit_smooths_rounded_tables_and_lorentzian_form():
    """TableFit through a table rounded to 1e-6 recovers the index to ~1e-6 and its slope to ~1e-5 /um (a spline
    through the rounded points would not); it refuses wavelengths outside its window. Lorentzian is Meep's lossless
    susceptibility form."""
    wl = np.arange(1.0, 2.0, 0.006)
    table = np.round(sellmeier_index(wl), 6)
    fit = TableFit(wl, table, (1.3, 1.8), 6)
    q = np.linspace(1.45, 1.65, 41)
    assert fit.max_residual < 1e-6
    assert np.abs(fit(q) - sellmeier_index(q)).max() < 1e-6
    h = 1e-5
    slope = (sellmeier_index(q + h) - sellmeier_index(q - h)) / (2 * h)
    assert np.abs(fit.derivative(q) - slope).max() < 2e-5
    with pytest.raises(ValueError):
        fit(1.9)
    lor = Lorentzian(2.0, (0.2, 5.0), (1.5, 0.3))
    assert np.isclose(lor(1.55), 2.0 + 1.5 * 1.55 ** 2 / (1.55 ** 2 - 0.04) + 0.3 * 1.55 ** 2 / (1.55 ** 2 - 25.0))
    assert np.isclose(lor.index(1.55) ** 2, lor(1.55))


def test_sellmeier_form():
    """Sellmeier evaluates n^2 = 1 + sum A wl^2 / (wl^2 - B) (here Malitson's fused silica, 1.44402 at 1.55 um)."""
    silica = Sellmeier(((0.6961663, 0.0684043**2), (0.4079426, 0.1162414**2), (0.8974794, 9.896161**2)))
    assert abs(silica(1.55) - 1.444024) < 1e-6
    wl = np.array([1.5, 1.6])
    assert np.allclose(silica(wl) ** 2, 1 + sum(a * wl**2 / (wl**2 - b) for a, b in silica.terms))


def test_save_and_load_run_round_trip(tmp_path):
    """eme.save_run / eme.load_run keep every array the cascade needs, with and without reciprocity-form interfaces."""
    rng = np.random.default_rng(0)
    m, n = 4, 3

    def cmat(*shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    for general in (False, True):
        runs = []
        for _ in range(2):
            cells = [eme.Cell(length=1.0 + k, neff=cmat(m), te=rng.random(m), pml=rng.random(m), power=cmat(m, m),
                              gram=cmat(m, m), info=dict(curvature=0.01 * k, heading=0.1 * k)) for k in range(n)]
            ifaces = [eme.Interface(p=cmat(m, m), q=cmat(m, m), **({key: cmat(m, m) for key in ("r_fb", "r_ff", "r_bb")}
                                                                    if general else {})) for _ in range(n - 1)]
            runs.append((cells, ifaces))
        path = tmp_path / f"run_{general}.npz"
        eme.save_run(path, [1.5, 1.6], runs, settings=dict(radius=30.0))
        cells, ifaces, wl, st = eme.load_run(path, 1)
        assert wl == 1.6 and st == dict(radius=30.0)
        for a, b in zip(cells, runs[1][0]):
            assert a.length == b.length and a.info == b.info
            assert all(np.array_equal(getattr(a, f), getattr(b, f)) for f in ("neff", "te", "pml", "power", "gram"))
        for a, b in zip(ifaces, runs[1][1]):
            assert a.general == general
            for f in ("p", "q", "r_fb", "r_ff", "r_bb"):
                assert (getattr(a, f) is None and getattr(b, f) is None) or np.array_equal(getattr(a, f), getattr(b, f))


@pytest.mark.parametrize("general", [False, True])
def test_pardiso_and_superlu_give_the_same_modes(general):
    """The two factorizations: the same n_eff and fields (forward and backward) to round-off, 2N and 4N."""
    from segmented_eme.solver import pardiso_available
    if not pardiso_available():
        pytest.skip("pydiso (MKL PARDISO) not installed")
    grid = pml_grid(step=0.08)
    eps = anisotropic_ridge_tensors(grid) if general else ridge_tensors(grid)
    solver = ModeSolver(grid, eps)
    a = solver.solve(WL, num_modes=5, n_guess=1.9, backward=True, factorization="pardiso")
    b = solver.solve(WL, num_modes=5, n_guess=1.9, backward=True, factorization="superlu")
    assert a.info["factorization"] == "pardiso" and b.info["factorization"] == "superlu"
    assert np.abs(a.neff - b.neff).max() < 1e-11
    for x, y in ((a, b), (a.backward, b.backward)):
        for c in x.fields:
            assert np.abs(x.fields[c] - y.fields[c]).max() < 1e-8 * np.abs(y.fields[c]).max()


def test_pardiso_falls_back_to_superlu_when_missing(monkeypatch):
    from segmented_eme import solver as solver_module
    monkeypatch.setattr(solver_module, "pardiso_available", lambda: False)
    monkeypatch.setattr(solver_module, "_warned_no_pardiso", False)
    grid = pml_grid(step=0.1)
    with pytest.warns(RuntimeWarning, match="SuperLU"):
        modes = ModeSolver(grid, ridge_tensors(grid)).solve(WL, num_modes=3, n_guess=1.9)
    assert modes.info["factorization"] == "superlu"
    with pytest.raises(ValueError):
        ModeSolver(grid, ridge_tensors(grid)).solve(WL, num_modes=3, n_guess=1.9, factorization="umfpack")
