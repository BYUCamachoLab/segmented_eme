"""The method in gyrotropic (magneto-optical) films, whose permittivity is not symmetric (segmented_eme.eme gives the
interfaces, ModeSolver.solve(backward=True) the two sets of modes and their adjoints).

The film is the biaxial one of tfln_bend.biaxial plus i G x (a Hermitian, lossless tensor) with an exaggerated |G| = 0.1 in
a tilted direction, on the paper's ridge and the 90 degree bend at R = 30 um. There is no FDTD reference. Three tests:

  modes    the mode solver against exact solutions: plane waves in the bulk film, and the TM mode of a slab magnetized
           across the guide, whose index depends on the direction of propagation;
  exact    the bend on a small closed grid where all 4N modes of every cell are found and each interface is solved exactly
           (complete bases, nothing truncated or projected), against 30-mode projection cascades, with and without G;
  passive  30-mode cascades with PML as in the paper (40 nm mesh): biorthogonality, the largest power gain, and the time a
           cell takes against the same cell without G.

    python -m analysis.gyrotropic --workers 32          ->  data/gyrotropic.json  (about 50 minutes, most of it 'exact')
"""
import argparse
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.linalg as sl
from scipy.optimize import brentq

from segmented_eme import Grid, Material, ModeSolver, eme, uniform_axis
from segmented_eme.geometry import CrossSection, bend_transform, from_suv
from segmented_eme.smoothing import sample_eps_mu
from shapely.geometry import box
from tfln_bend import biaxial, cells as tc
from tfln_bend.geometry import bend_cells, rotated_ln_tensor

from .common import DATA
from .interfaces import power_gain

WL, RADIUS, K0 = 1.55, 30.0, 2 * np.pi / 1.55
G_DIR = np.array([0.48, 0.64, 0.60])            # unit vector in the chip frame


def gyration(g):
    x, y, z = g * G_DIR
    return 1j * np.array([[0, z, -y], [-z, 0, x], [y, -x, 0]])


def film(heading, g):
    return Material(from_suv(rotated_ln_tensor(heading, biaxial.chip_tensor(WL) + gyration(g))), name="film")


def solver(cell, g, grid):
    _, oxide, clad = tc.materials("constant", cell.heading)
    xs = tc.ridge_cross_section(film(cell.heading, g), oxide=oxide, cladding=clad)
    eps, mu = sample_eps_mu(xs, grid, wavelength=WL)
    return ModeSolver(grid, bend_transform(eps, grid, cell.curvature), bend_transform(mu, grid, cell.curvature))


# ---- modes against exact solutions

def bulk_error(g):
    """Largest error in n^2 of the two plane waves along the guide axis, any orientation of tensor and magnetization."""
    e = film(0.7, g).eps
    grid = Grid(uniform_axis(0, 0.4, 0.1, periodic=True), uniform_axis(0, 0.4, 0.1, periodic=True))
    eps = {c: np.broadcast_to(e, (*grid.shape, 3, 3)).copy() for c in ("Ex", "Ey", "Ez")}
    vals = sl.eigvals(ModeSolver(grid, eps).operators(WL).m.toarray()) / K0
    exact = np.linalg.eigvals(e[:2, :2] - np.outer(e[:2, 2], e[2, :2]) / e[2, 2])
    return float(max(np.abs(vals ** 2 - x).min() for x in exact)), np.sqrt(exact.real).tolist()


def slab_exact(g, direction, eps=4.8, n_sub=1.444, n_top=1.0, d=0.4):
    """TM index of a slab with eps_yz = i g = -eps_zy (magnetized across the guide), from Hx'' + (k0^2 eps_eff - beta^2)
    Hx = 0 with Hx and Ez = -i (g beta Hx + eps Hx') / (k0 (eps^2 - g^2)) continuous."""
    det, eff = eps ** 2 - g ** 2, eps - g ** 2 / eps

    def f(n):
        kap = K0 * np.sqrt(eff - n ** 2)
        qs, qt, b = K0 * np.sqrt(n ** 2 - n_sub ** 2), K0 * np.sqrt(n ** 2 - n_top ** 2), direction * n * K0
        a0, a1 = (det * qs / n_sub ** 2 - g * b) / eps, (-det * qt / n_top ** 2 - g * b) / eps
        c, s = np.cos(kap * d), np.sin(kap * d)
        return (-kap * s + a0 * c) - a1 * (c + a0 / kap * s)
    ns = np.linspace(n_sub + 1e-6, np.sqrt(eff) - 1e-6, 4000)
    v = np.array([f(n) for n in ns])
    i = np.flatnonzero(np.sign(v[1:]) != np.sign(v[:-1]))[-1]
    return brentq(f, ns[i], ns[i + 1], xtol=1e-14)


def slab_fd(g, direction, h):
    e = np.diag([4.8, 4.8, 4.8]).astype(complex)
    e[1, 2], e[2, 1] = 1j * g, -1j * g
    xs = CrossSection(Material.isotropic(1.0)).add(box(-9, 0, 9, 0.4), Material(e)).add(
        box(-9, -9, 9, 0), Material.isotropic(1.444))
    grid = Grid(uniform_axis(0, 3 * h, h, periodic=True), uniform_axis(-3.0, 3.0, h))
    eps, mu = sample_eps_mu(xs, grid)
    m = ModeSolver(grid, eps, mu).solve(WL, 4, slab_exact(0.0, 1), direction=direction, formulation="4N")
    tm = np.abs(m.fields["Hx"]).max((1, 2)) > np.abs(m.fields["Hy"]).max((1, 2))
    return float(m.neff.real[tm].max())


# ---- the package's 30-mode projection cascade

def guided(neff, pml, count=2):
    ok = np.flatnonzero(pml < 0.05)
    return ok[np.argsort(-neff.real[ok])][:count]


def gauge(modes):
    """(indices, factors) of the two highest guided modes; the factors give unit power and a real, positive integral of
    Ex, so that amplitudes compare between solvers."""
    which = guided(modes.neff, modes.pml_fraction())
    total = (modes._flat("Ex")[which] * modes.w_ex).sum(1)
    return which, np.abs(total) / total / np.sqrt(np.abs(np.real(np.diag(modes.power_matrix())))[which])


def solve_block(job):
    """Consecutive cells and the interfaces between them, with the first and last cells' port gauges."""
    cells, g, grid_kw = job
    grid = tc.ridge_grid(**grid_kw)
    out, ifaces, prev, pair, first, seconds = [], [], None, 0.0, None, []
    for c in cells:
        t = time.time()
        modes = solver(c, g, grid).solve(WL, 30, 1.95, backward=True)
        seconds.append(time.time() - t)
        eye = np.eye(modes.num_modes)
        checks = [(modes, modes.adjoint or modes.backward)] + ([(modes.backward, modes.backward.adjoint)] if g else [])
        pair = max([pair] + [float(np.abs(m.reciprocity(a) / -2 - eye).max()) for m, a in checks])
        if prev is not None:
            ifaces.append(eme.Interface.between(prev, modes))
        out.append(eme.Cell.from_modes(modes, c.length))
        ends = (gauge(modes), gauge(modes.backward))
        first, prev = first or ends, modes
    return out, ifaces, first, ends, pair, float(np.median(seconds))


def run_bend(pool, num_cells, g, grid_kw, workers):
    """(cells, S-matrix, forward and backward 2 x 2 blocks between the guided modes, biorthogonality, time per cell)."""
    path = bend_cells(RADIUS, num_cells)
    edges = np.unique(np.linspace(0, num_cells - 1, min(workers, num_cells - 1) + 1).round().astype(int))
    res = list(pool.map(solve_block, [(path[a:b + 1], g, grid_kw) for a, b in zip(edges, edges[1:])]))
    cells = res[0][0] + [c for r in res[1:] for c in r[0][1:]]
    ifaces = [i for r in res for i in r[1]]
    s = eme.cascade(cells, ifaces, WL)
    (fl, bl), (fr, br) = res[0][2], res[-1][3]

    def block(a, src, dst):
        return a[np.ix_(dst[0], src[0])] * src[1][None, :] / dst[1][:, None]
    return cells, s, block(s[2], fl, fr), block(s[1], br, bl), max(r[4] for r in res), float(np.median([r[5] for r in res]))


# ---- the exact reference: every mode of every cell

def full_basis(job):
    cell, g, grid_kw = job
    ops = solver(cell, g, tc.ridge_grid(**grid_kw)).operators(WL)
    beta, x = sl.eig(ops.m.toarray())
    n = ops.n
    pw = np.real(np.sum(ops.w_ex.real[:, None] * x[:n] * np.conj(x[3 * n:])
                        - ops.w_ey.real[:, None] * x[n:2 * n] * np.conj(x[2 * n:3 * n]), axis=0))
    prop = np.abs(beta.imag) < 1e-7 * K0
    fwd = np.where(prop, pw > 0, beta.imag > 0)
    if fwd.sum() != 2 * n:
        raise RuntimeError(f"{fwd.sum()} forward modes, expected {2 * n}")
    total = (ops.w_ex[:, None] * x[:n]).sum(0)
    x = x * np.where(prop, np.exp(-1j * np.angle(total)) / np.sqrt(np.abs(pw)), 1.0)     # the gauge of gauge()
    order_f = np.flatnonzero(fwd)[np.argsort(-np.where(prop, beta.real, -np.inf)[fwd])]
    order_b = np.flatnonzero(~fwd)[np.argsort(np.where(prop, beta.real, np.inf)[~fwd])]
    return beta[order_f] / K0, -beta[order_b] / K0, x[:, order_f], x[:, order_b]


def exact_bend(pool, num_cells, g, grid_kw):
    cells = bend_cells(RADIUS, num_cells)
    b = list(pool.map(full_basis, [(c, g, grid_kw) for c in cells]))
    m = b[0][0].size
    s = eme.propagation_smatrix(b[0][0], cells[0].length, K0, b[0][1])
    for left, right, cell in zip(b, b[1:], cells[1:]):
        # F^L a + B^L b = F^R c + B^R d, solved for the outgoing (c, b).
        out = np.linalg.solve(np.hstack([right[2], -left[3]]), np.hstack([left[2], -right[3]]))
        s = eme.star(eme.star(s, (out[m:, :m], out[m:, m:], out[:m, :m], out[:m, m:])),
                     eme.propagation_smatrix(right[0], cell.length, K0, right[1]))
    return s[2][:2, :2], s[1][:2, :2]


def run_modes(g, pool, workers):
    out = {}
    err, n = bulk_error(g)
    out["bulk"] = dict(error_n2=err, n=n)
    print(f"bulk film: n = {n}, error in n^2 {err:.1e}", flush=True)
    ref = [slab_exact(g, d) for d in (1, -1)]
    out["slab"] = dict(exact=ref, steps=[0.02, 0.01, 0.005], fd=[[slab_fd(g, d, h) for d in (1, -1)]
                                                               for h in (0.02, 0.01, 0.005)])
    print(f"slab TM: exact forward {ref[0]:.8f} backward {ref[1]:.8f}, difference {ref[0] - ref[1]:+.4e}")
    for h, (a, b) in zip(out["slab"]["steps"], out["slab"]["fd"]):
        print(f"   {1e3 * h:4.0f} nm: errors {a - ref[0]:+.2e} {b - ref[1]:+.2e}, difference {a - b:+.4e}", flush=True)
    return out


def run_exact(g, pool, workers):
    out = {}
    small = dict(fine=0.1, coarse=0.25, x_range=(-2.4, 1.8), y_range=(-1.2, 1.3), pml=0.0)
    out["exact"] = []
    for gg in (0.0, g):
        for num in (12, 24):
            ref_f, ref_b = exact_bend(pool, num, gg, small)
            _, _, pf, pb, pair, _ = run_bend(pool, num, gg, small, workers)
            row = dict(g=gg, cells=num, biorthogonality=pair)
            for name, p, r in (("forward", pf, ref_f), ("backward", pb, ref_b)):
                phase = float(np.angle(p[0, 0] / r[0, 0]))
                row[name] = dict(power=(np.abs(p) ** 2).tolist(), exact=(np.abs(r) ** 2).tolist(),
                                 phase=float(np.angle(p[0, 0])), exact_phase=float(np.angle(r[0, 0])))
                print(f"g = {gg}, {num} cells, {name}: mode 1 -> 1 {abs(p[0, 0]) ** 2:.6f} (exact "
                      f"{abs(r[0, 0]) ** 2:.6f}), 1 -> 2 {abs(p[1, 0]) ** 2:.6f} ({abs(r[1, 0]) ** 2:.6f}), 2 -> 1 "
                      f"{abs(p[0, 1]) ** 2:.6f} ({abs(r[0, 1]) ** 2:.6f}); phase error {phase:+.2e} rad", flush=True)
            row["nonreciprocal_phase"] = float(np.angle(pf[0, 0] / pb[0, 0]))
            row["exact_nonreciprocal_phase"] = float(np.angle(ref_f[0, 0] / ref_b[0, 0]))
            print(f"    forward - backward phase {row['nonreciprocal_phase']:+.5f} (exact "
                  f"{row['exact_nonreciprocal_phase']:+.5f}) rad", flush=True)
            out["exact"].append(row)
    return out


def run_passive(g, pool, workers):
    out = {"passive": []}
    prod = dict(fine=0.04, coarse=0.2, x_range=(-8.0, 3.0), y_range=(-2.3, 2.6), pml=1.0)
    for num in (30, 60, 120):
        cells, s, pf, pb, pair, seconds = run_bend(pool, num, g, prod, workers)
        gain = power_gain(cells, s)
        out["passive"].append(dict(cells=num, biorthogonality=pair, gain=gain, forward=(np.abs(pf) ** 2).tolist(),
                                   backward=(np.abs(pb) ** 2).tolist(), seconds_per_cell=seconds))
        print(f"{num} cells: biorthogonal to {pair:.1e}; largest gain - 1 {gain - 1:+.2e}; mode 1 -> 2 forward "
              f"{abs(pf[1, 0]) ** 2:.5f}, backward {abs(pb[1, 0]) ** 2:.5f}; {seconds:.1f} s per cell", flush=True)
    seconds = run_bend(pool, 60, 0.0, prod, workers)[-1]
    out["seconds_per_cell_reciprocal"] = seconds
    print(f"without G: {seconds:.1f} s per cell", flush=True)
    return out


PARTS = dict(modes=run_modes, exact=run_exact, passive=run_passive)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--parts", nargs="+", choices=("modes", "exact", "passive"), default=["modes", "exact", "passive"])
    args = ap.parse_args()
    g = 0.1
    new = dict(g=g, g_direction=G_DIR.tolist(), radius=RADIUS)
    # Spawned workers read these and run one thread each; this process keeps its threads for the large solves.
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for part in args.parts:
            new.update(PARTS[part](g, pool, args.workers))
    path = DATA / "gyrotropic.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **new}, indent=1) + "\n")


if __name__ == "__main__":
    main()
