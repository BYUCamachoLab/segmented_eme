"""Loading runs and the extrapolation rules shared by the analysis scripts."""
import glob
import json
from pathlib import Path

import numpy as np

from segmented_eme import eme

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
DATA = ROOT / "data"


def load_jsonl(*patterns):
    """All rows of the JSON-lines files matching the glob patterns (relative to runs/ unless absolute)."""
    rows = []
    for pattern in patterns:
        for path in sorted(glob.glob(str(RUNS / pattern))):
            rows += [json.loads(line) for line in open(path) if line.strip()]
    return rows


# seg_eme runs ---------------------------------------------------------------------------------------------------------

def seg_eme_files(family, cells, fine):
    """The files of one seg_eme run family (runs/seg_eme/<family>_c<cells>_f<fine>_w*.npz), in any split over
    wavelengths."""
    return sorted(glob.glob(str(RUNS / "seg_eme" / f"{family}_c{cells}_f{fine}_w*.npz")))


def seg_eme_spectrum(paths, cascade="forward"):
    """{wavelength: summary} over all files: the TE0 budget of the projection cascade stored by tfln_bend.run_bend
    ('forward': without the interfaces' reflections, 'bidirectional': with them), plus

    phi        arg S21 (TE0 -> TE0) with its whole turns of 2 pi taken from the cells' TE0 phase integral,
    phi_local  that integral, (2 pi / wl) sum Re n_eff(TE0 of the cell) L_cell.

    Only the small per-mode arrays are read; the interface matrices stay on disk."""
    key = {"forward": "project_forward", "bidirectional": "project"}[cascade]
    out = {}
    for path in paths:
        with np.load(path, allow_pickle=True) as d:
            wavelengths = np.ravel(d["wavelengths"])
            budgets = json.loads(str(d["budgets"]))
            lengths = d["cell_length"]
            neff, te, pml = d["neff"], d["te_fraction"], d["pml_fraction"]
        for i, wl in enumerate(wavelengths):
            b = dict(budgets[i][key])
            re_im = b.pop("s21_te0")
            s21 = complex(*re_im) if isinstance(re_im, list) else complex(re_im)
            cells = [eme.Cell(length=float(lengths[k]), neff=np.asarray(neff[i][k]), te=np.asarray(te[i][k]),
                              pml=np.asarray(pml[i][k]), power=None, gram=None) for k in range(lengths.size)]
            phi_local = 2 * np.pi / wl * sum(c.neff[eme.identify(c)[0]].real * c.length for c in cells)
            phi = phi_local + np.angle(np.exp(1j * (np.angle(s21) - phi_local)))
            out[round(float(wl), 4)] = dict(b, s21=s21, phi=phi, phi_local=phi_local)
    return out


def seg_eme_settings(path):
    with np.load(path, allow_pickle=True) as d:
        return json.loads(str(d["settings"]))


def column(spectrum, wavelengths, quantity):
    """One quantity of a spectrum on the given wavelengths (NaN where missing)."""
    return np.array([spectrum[w][quantity] if w in spectrum else np.nan for w in wavelengths])


# Extrapolation ------------------------------------------------------------------------------------------------------

def cells_limit(p_n, p_2n):
    """N -> infinity from N and 2N equal cells: the projection interfaces converge as 1/N."""
    return 2 * np.asarray(p_2n) - np.asarray(p_n)


def mesh_limit(p_coarse, p_fine):
    """Mesh step -> 0 from steps h and h/2 (second order): P(h/2) + [P(h/2) - P(h)] / 3."""
    return np.asarray(p_fine) + (np.asarray(p_fine) - np.asarray(p_coarse)) / 3


def resolution_limit(v1, v2, r1, r2):
    """Resolution -> infinity from resolutions r1 < r2 (second order, P_inf + a / r^2)."""
    w = (1 / r2 ** 2) / (1 / r1 ** 2 - 1 / r2 ** 2)
    return np.asarray(v2) + (np.asarray(v2) - np.asarray(v1)) * w


def aligned_limit(limit, coarse, fine, peak_coarse, peak_fine, wl_out, quantities):
    """Extrapolate two spectra of one structure, at a coarse and a fine discretization, whose TM0 fringe peak moves
    in wavelength between them.

    The discretization shifts the fringe as well as changing its height (Meep's peak moves 5-6 nm between 30 and
    40 px/um). Extrapolated one wavelength at a time, the shift leaks into the height: with the peak moving as
    1/res^2, the fringe's curvature turns it into a 1/res^4 term that the extrapolation amplifies, and the curve near
    the peak comes out too high (the control turn's Meep 30/40 curve peaked at 8.58 % against 8.32 % from its peak
    values). So the peak position is extrapolated first, x_inf = limit(x_coarse, x_fine); each spectrum is shifted so
    that its peak sits at x_inf; and the shifted spectra are extrapolated wavelength by wavelength:

        P_inf(wl) = limit(P_coarse(wl + x_coarse - x_inf), P_fine(wl + x_fine - x_inf)).

    At x_inf this is limit(peak heights), the peak-value extrapolation. Every quantity gets the same shift. Each
    spectrum is interpolated with a cubic spline in wavelength; where the shifted wavelength falls outside a spectrum's
    data the result is NaN (no extrapolation in wavelength).

    coarse, fine: dicts with 'wl' and the quantities; peak_*: TM0 peak wavelengths; limit: f(coarse, fine).
    Returns ({quantity: values on wl_out}, x_inf)."""
    from scipy.interpolate import CubicSpline

    x_inf = float(limit(peak_coarse, peak_fine))
    wl_out = np.asarray(wl_out, float)

    def shifted(spectrum, x_peak, quantity):
        wl = np.asarray(spectrum["wl"], float)
        y = np.asarray(spectrum[quantity], float)
        ok = np.isfinite(y)
        x = wl_out + (x_peak - x_inf)
        v = CubicSpline(wl[ok], y[ok])(x)
        v[(x < wl[ok][0] - 1e-9) | (x > wl[ok][-1] + 1e-9)] = np.nan
        return v

    return {q: limit(shifted(coarse, peak_coarse, q), shifted(fine, peak_fine, q)) for q in quantities}, x_inf


def parabola_peak(wl, y, lo=None, hi=None):
    """Peak position and height of a parabola through the highest point in [lo, hi] and its two neighbours (NaN
    points skipped); NaN if the highest point is at the edge of the window (no peak inside)."""
    wl, y = np.asarray(wl, float), np.asarray(y, float)
    keep = (wl >= (-np.inf if lo is None else lo - 1e-9)) & (wl <= (np.inf if hi is None else hi + 1e-9)) & np.isfinite(y)
    wl, y = wl[keep], y[keep]
    j = int(np.argmax(y)) if len(y) else 0
    if not 0 < j < len(y) - 1:
        return np.nan, np.nan
    c = np.polyfit(wl[j - 1:j + 2], y[j - 1:j + 2], 2)
    x0 = -c[1] / (2 * c[0])
    return float(x0), float(np.polyval(c, x0))


# Meep runs ----------------------------------------------------------------------------------------------------------

def meep_turn(name, min_resolution=20):
    """{resolution: spectra} of references/meep/turn.py runs runs/meep/<name>_res<r>.npz: TE0, TM0 and the third
    output band, and 'missing' = 1 - (the three bands) - reflection, the power in no guided band."""
    out = {}
    for path in sorted(glob.glob(str(RUNS / "meep" / f"{name}_res*.npz"))):
        with np.load(path, allow_pickle=True) as d:
            res = int(d["resolution"])
            if res < min_resolution:
                continue
            p = np.abs(d["s21"]) ** 2
            out[res] = dict(wl=np.asarray(d["wavelengths"]), te0=p[0], tm0=p[1], band3=p[2],
                            missing=1 - p.sum(axis=0) - np.abs(d["s11"]) ** 2)
    return dict(sorted(out.items()))
