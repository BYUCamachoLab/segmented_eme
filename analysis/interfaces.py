"""Interface methods compared on the saved runs: the projection against plain mode matching and the polar correction.

Each saved run holds every cell's modes and every interface's overlaps, so the cascade can be recomputed with any
interface method without new mode solves (segmented_eme.eme.cascade(method=...)). Plain mode matching and the polar
correction need cells with mirror symmetry along the guide; the full x-cut tensor has only the projection's reciprocity
form, which is shown alongside.

For each run, at 1.55 um:
- sigma_min of every interface's overlap O = (P + Q) / 2 (for the full tensor, the reciprocity block -r_fb / 2): it
  falls to ~1e-15 where a mode enters or leaves the cell's mode window and has no partner across the interface. The
  mode that carries the smallest singular value and its power in the PML are recorded.
- each cell's biorthogonality residual, max |G - I| of its Gram matrix under the unconjugated product (mirror-
  symmetric cells only; analysis/biorthogonality.py covers the full tensor's forward-backward pairing);
- per method, the bidirectional cascade's TE0 transmission, the power in no mode (1 - transmitted - reflected), the
  largest power gain max P_out / P_in over every input (above 1, the cascade creates power) and, for reference, the
  largest singular value of the S-matrix in the amplitude basis. Power is Re(a^T X a*) with each port cell's power
  matrix X (eme.power), which is not diagonal once modes reach into the PML; the singular value is then not a
  passivity test (the control turn's projection reads 1.015 at 480 cells, its power gain 1). X is positive definite
  in every run here, so the gain is a generalised Hermitian eigenvalue.

Runs: runs/seg_eme/<family>_c<N>_f0.02_w*.npz for N in CELL_COUNTS (120 and 240 from the production runs, 30, 60
and 480 from slurm/submit_paper_runs.sh cell_sweep).

    python -m analysis.interfaces          ->  data/interfaces.npz
"""
import numpy as np
from scipy.linalg import eigh

from segmented_eme import eme

from .common import DATA, seg_eme_files

FAMILIES = {"turn30_control": "R = 30 um turn, control crystal",
            "turn30_constant_arithmetic": "R = 30 um turn, x-cut, diagonal model",
            "turn30_constant_full": "R = 30 um turn, x-cut, full tensor",
            "bend100_constant_arithmetic": "R = 100 um bend, x-cut, diagonal model",
            "bend100_constant_full": "R = 100 um bend, x-cut, full tensor"}
CELL_COUNTS = (30, 60, 120, 240, 480)
METHODS = ("project", "plain", "polar")
WAVELENGTH = 1.55
SINGULAR = 1e-6


def find_run(family, cells, wavelength=WAVELENGTH):
    """(path, index) of the wavelength in the family's 20 nm runs at this cell count, or None."""
    for path in seg_eme_files(family, cells, "0.02"):
        with np.load(path) as d:
            hit = np.flatnonzero(np.isclose(d["wavelengths"], wavelength))
        if hit.size:
            return path, int(hit[0])
    return None


def overlap(iface):
    return -iface.r_fb / 2 if iface.general else (iface.p + iface.q) / 2


def full_matrix(s):
    """The S-matrix as one block matrix: inputs (port 1, port 2) -> outputs (port 1, port 2)."""
    return np.block([[s[0], s[1]], [s[2], s[3]]])


def largest_singular_value(s):
    return float(np.linalg.svd(full_matrix(s), compute_uv=False)[0])


def port_power_metric(first, last):
    """Block-diagonal M with power = a^H M a for amplitudes a on both ports (eme.power: Re(a^T X a*))."""
    return _metric(first.power, last.power)


def _metric(*powers):
    blocks = [(np.conj(p) + p.T) / 2 for p in powers]
    n1, n2 = (b.shape[0] for b in blocks)
    return np.block([[blocks[0], np.zeros((n1, n2))], [np.zeros((n2, n1)), blocks[1]]])


def power_gain(cells, s):
    """max over inputs of output power / input power; needs a positive definite power metric."""
    m = port_power_metric(cells[0], cells[-1])
    out = m
    if cells[0].neff_b is not None:                    # gyrotropic cells: waves enter and leave a port in other modes
        m = _metric(cells[0].power, -cells[-1].power_b)
        out = _metric(-cells[0].power_b, cells[-1].power)
    if np.linalg.eigvalsh(m)[0] <= 0:
        raise ValueError("the port power metric is not positive definite")
    a = full_matrix(s)
    return float(eigh(a.conj().T @ out @ a, m, eigvals_only=True)[-1])


def analyse(cells, ifaces, wavelength):
    sigma, worst_pml = [], []
    for k, iface in enumerate(ifaces):
        u, s, vh = np.linalg.svd(overlap(iface))
        sigma.append(s[-1])
        # u lives on the left cell's modes, vh on the right cell's: take the larger PML fraction of the two.
        worst_pml.append(max(cells[k].pml[np.argmax(np.abs(u[:, -1]))], cells[k + 1].pml[np.argmax(np.abs(vh[-1]))]))
    out = dict(sigma_min=np.array(sigma), worst_mode_pml=np.array(worst_pml),
               heading=np.array([c.info.get("heading", np.nan) for c in cells[1:]]),
               # The stored Gram matrix tests biorthogonality only with mirror symmetry; for the full tensor the
               # pairing is forward-backward (analysis/biorthogonality.py solves cells for it).
               gram_residual=np.nan if ifaces[0].general else
               max(float(np.abs(c.gram - np.eye(c.gram.shape[0])).max()) for c in cells))
    for method in METHODS:
        if method != "project" and ifaces[0].general:
            out[method] = dict(te0=np.nan, tm0=np.nan, missing=np.nan, gain=np.nan, smax=np.nan)
            continue
        s = eme.cascade(cells, ifaces, wavelength, method)
        b = eme.budget(cells, s)
        out[method] = dict(te0=b["te0"], tm0=b["tm0"], missing=b["missing"], gain=power_gain(cells, s),
                           smax=largest_singular_value(s))
    return out


def main():
    data = {}
    for family, label in FAMILIES.items():
        print(f"\n== {family}: {label}")
        print(f"{'cells':>5} {'gram res':>9} {'#sing':>5} {'min sig':>8} | " +
              " | ".join(f"{m:>7}: {'TE0':>9} {'missing':>10} {'gain':>9} {'max sv':>9}" for m in METHODS))
        counts = []
        for n in CELL_COUNTS:
            hit = find_run(family, n)
            if hit is None:
                continue
            cells, ifaces, wl, _ = eme.load_run(*hit)
            r = analyse(cells, ifaces, wl)
            counts.append(n)
            singular = r["sigma_min"] < SINGULAR
            print(f"{n:5d} {r['gram_residual']:9.1e} {singular.sum():5d} {r['sigma_min'].min():8.1e} | " +
                  " | ".join(f"{m:>7}: {r[m]['te0']:9.4g} {r[m]['missing']:+10.2e} {r[m]['gain']:9.4g} {r[m]['smax']:9.4g}"
                             for m in METHODS))
            if singular.any():
                print(f"      PML fraction of the mode behind each singular interface: "
                      f"{np.round(r['worst_mode_pml'][singular], 2).tolist()[:8]}")
            key = f"{family}_c{n}"
            data.update({f"{key}_sigma_min": r["sigma_min"], f"{key}_worst_mode_pml": r["worst_mode_pml"],
                         f"{key}_heading": r["heading"], f"{key}_gram_residual": r["gram_residual"]})
            for m in METHODS:
                for q in ("te0", "tm0", "missing", "gain", "smax"):
                    data[f"{key}_{m}_{q}"] = r[m][q]
        data[f"{family}_cells"] = np.array(counts)
    DATA.mkdir(exist_ok=True)
    np.savez(DATA / "interfaces.npz", wavelength=WAVELENGTH, families=np.array(list(FAMILIES)),
             labels=np.array(list(FAMILIES.values())), **data)
    print(f"\nsaved {DATA / 'interfaces.npz'}")


if __name__ == "__main__":
    main()
