"""Phase references for the R = 100 um bend (the 90 degree half): Meep with its grid dispersion removed, and two
models built from MPB's straight- and bent-guide indices.

Meep's grid dispersion. At 30 px/um the FDTD guide's index is off by a few 1e-3 and depends on the guide's heading
against the grid. Bloch-periodic straight guides at headings 0, 26.6, 45, 63.4 and 90 degrees
(references/meep/bloch_cells.py) measure n_FDTD; MPB gives n_exact (references/mpb/straight_index.py, the mean over
112-160 px/um). dn(theta) = n_FDTD - n_exact is even about 0 and 90 degrees (mirror symmetry of grid and crystal), so
at each wavelength it is fitted as sum_m c_m cos(2 m theta), and the bend's phase is corrected by

    phi_corr = phi_meep - (2 pi / wl) int_0^L dn(theta(s), wl) ds.

Phase integral: (2 pi / wl) int_0^L n_exact(theta(s), wl) ds, the straight guide's exact index followed along the
path. It ignores everything curvature does (the mode's outward shift, TE-TM conversion).

Semi-analytic model: the phase integral plus MPB's curvature shift of the local index (references/mpb/bent_index.py,
R = 100 um against straight). The shift is second order in curvature, so along the clothoid ramps it is scaled by
(kappa(s) R)^2; it is taken at 1.55 um and held fixed over the band.

All phases use exp(+i beta L). A solver's S21 fixes its phase modulo 2 pi; the whole turns are taken from the phase
integral, which is accurate to far better than a turn.
"""
import numpy as np
from scipy.constants import c as C_LIGHT

from tfln_bend.geometry import bend_length, curvature, heading

from .common import load_jsonl, RUNS

RADIUS = 100.0
LENGTH = bend_length(RADIUS)
S_GRID = np.linspace(0, LENGTH, 4001)
THETA_S = heading(S_GRID, RADIUS)
# MPB's reference index is the mean over these resolutions (references/mpb/straight_index.py, EXACT_RESOLUTIONS).
EXACT_RESOLUTIONS = (112, 128, 160)
MEEP_BAND = (1.5, 1.6)


def cos_basis(theta_rad, terms):
    return np.column_stack([np.cos(2 * m * np.asarray(theta_rad)) for m in range(terms)])


def path_average(f_of_theta):
    """(1/L) int_0^L f(theta(s)) ds."""
    return np.trapezoid(f_of_theta(THETA_S), S_GRID) / LENGTH


def mpb_exact(rows, band="n1", materials="constant"):
    """{theta_deg: polynomial n(wl)} of MPB's full-tensor index, averaged over EXACT_RESOLUTIONS: quadratic through
    three wavelengths, cubic through five or more. band 'n1' is TE0, 'n2' TM0."""
    table = {}
    for r in rows:
        if r["model"] == "full" and r["res"] in EXACT_RESOLUTIONS and r.get("materials", "constant") == materials:
            table.setdefault(round(r["theta"], 3), {}).setdefault(r["wl"], []).append(r[band])
    fits = {}
    for theta, by_wl in table.items():
        wls = np.array(sorted(by_wl))
        if len(wls) >= 3:
            fits[theta] = np.polyfit(wls, [np.mean(by_wl[w]) for w in wls], 2 if len(wls) < 5 else 3)
    return fits


def grid_error(rows, exact, pol="te"):
    """Meep's index error n_FDTD - n_exact from the Bloch cells, each at the FDTD's own wavelength. Returns
    ({theta_deg: polynomial dn(wl)}, {theta_deg: (wl, dn, spread over grid offsets)})."""
    points = {}
    for r in rows:
        theta = round(r["theta_deg"], 3)
        if r.get("pol", "te") != pol or theta not in exact:
            continue
        wl = 1 / r["f_fdtd"]
        points.setdefault(theta, {}).setdefault(round(r["wl"], 4), []).append(
            (wl, r["n_fdtd"] - np.polyval(exact[theta], wl)))
    fits, raw = {}, {}
    for theta, by_target in points.items():
        # The axis-aligned guides were run at several offsets against the grid: average them.
        wl = np.array([np.mean([p[0] for p in v]) for v in by_target.values()])
        dn = np.array([np.mean([p[1] for p in v]) for v in by_target.values()])
        spread = max(np.ptp([p[1] for p in v]) for v in by_target.values())
        raw[theta] = (wl, dn, spread)
        if len(wl) >= 2:
            fits[theta] = np.polyfit(wl, dn, min(2, len(wl) - 1))
    return fits, raw


def angular_model(fits_by_theta, terms):
    """f(theta, wl) as a cos(2 m theta) series fitted at each wavelength to per-heading polynomials in wl. Returns
    (model(theta_rad, wl), the largest fit residual at the headings over 1.50-1.60 um)."""
    thetas = np.array(sorted(fits_by_theta))
    basis = cos_basis(np.radians(thetas), terms)

    def coefficients(wl):
        values = np.array([np.polyval(fits_by_theta[t], wl) for t in thetas])
        coef, *_ = np.linalg.lstsq(basis, values, rcond=None)
        return coef, values - basis @ coef

    residual = max(np.abs(coefficients(wl)[1]).max() for wl in (1.5, 1.55, 1.6))

    def model(theta_rad, wl):
        return cos_basis(np.atleast_1d(theta_rad), terms) @ coefficients(wl)[0]
    return model, residual


def curvature_shift(bent_rows, wl=1.55):
    """Path average of MPB's curvature shift of the TE0 index at R = 100 um, scaled by (kappa R)^2 along the path.
    Returns (average, {theta_deg: shift at the arc's curvature})."""
    rows = [r for r in bent_rows if r["model"] == "full" and abs(r["wl"] - wl) < 1e-9]
    top = max(r["res"] for r in rows)
    table = {(r["theta"], r["radius"]): r["n1"] for r in rows if r["res"] == top}
    thetas = sorted({t for t, _ in table})
    shift = np.array([table[(t, RADIUS)] - table[(t, None)] for t in thetas])
    coef, *_ = np.linalg.lstsq(cos_basis(np.radians(thetas), min(2, len(thetas))), shift, rcond=None)
    along = cos_basis(THETA_S, len(coef)) @ coef * (curvature(S_GRID, RADIUS) * RADIUS) ** 2
    return float(np.trapezoid(along, S_GRID) / LENGTH), dict(zip(thetas, shift)), top


def load_meep_bend(path):
    with np.load(path, allow_pickle=True) as d:
        wl, s21 = np.ravel(d["wavelengths"]), np.ravel(d["s21"])
    order = np.argsort(wl)
    return wl[order], s21[order]


def group_index(wl, phi):
    """n_g = (c / L) dphi/domega over the bend."""
    omega = 2 * np.pi * C_LIGHT / (np.asarray(wl) * 1e-6)
    return C_LIGHT / (LENGTH * 1e-6) * np.gradient(phi, omega)


def smooth(wl, phi):
    """phi(wavelength) as a cubic in k0 fitted on (wl, phi): the bend's phases are cubic in k0 to ~1e-5 rad over
    1.50-1.60 um, and unlike np.interp the fit does not clamp just outside the band."""
    coef = np.polyfit(2 * np.pi / np.asarray(wl), phi, 3)
    return lambda w: np.polyval(coef, 2 * np.pi / np.asarray(w, dtype=float))


def references(materials="constant", meep=None, bloch=None, terms=3, verbose=True):
    """The bend's phase references for one material model.

    materials: 'constant', 'table' or 'fit', selecting the MPB rows (and the Bloch-cell rows) of that model.
    meep: a references/meep/bend.py result (runs/meep/bend_R100*.npz) or None (no Meep phase; 'table' indices cannot
        be put into Meep).
    bloch: glob of the Bloch-cell results for the grid correction, from the same Meep build as the bend run.

    Returns a dict on Meep's wavelengths (1.50-1.60 um, 101 points without Meep): wl, phase_integral,
    semi_analytic; with Bloch-cell results the grid error (dn_raw, dn_model, dn_residual, dn_path) and grid_correction
    (the phase to subtract); and with Meep s21_meep, phi_meep (unwrapped, whole turns from the phase integral) and
    phi_corrected.
    """
    say = print if verbose else (lambda *a, **k: None)
    mpb_rows = load_jsonl("mpb/straight_index.jsonl")
    exact = mpb_exact(mpb_rows, materials=materials)
    say(f"[{materials}] MPB TE0 index at 1.55 um by heading: " +
        ", ".join(f"{t:.1f} {np.polyval(p, 1.55):.6f}" for t, p in sorted(exact.items())))

    if meep is not None:
        wl, s21 = load_meep_bend(RUNS / meep)        # an absolute path stays absolute
    else:
        wl, s21 = np.linspace(*MEEP_BAND, 101), None
    k0 = 2 * np.pi / wl

    n_model, n_residual = angular_model(exact, min(5, len(exact)))
    n_path = np.array([path_average(lambda th: n_model(th, w)) for w in wl])
    phase_integral = k0 * n_path * LENGTH
    shift, shift_by_theta, shift_res = curvature_shift(load_jsonl("mpb/bent_index.jsonl"))
    semi_analytic = phase_integral + k0 * shift * LENGTH
    say(f"  path-averaged index {np.interp(1.55, wl, n_path):.6f} at 1.55 um (cos fit residual {n_residual:.1e}); "
        f"curvature shift (MPB {shift_res} px/um) " +
        ", ".join(f"{t:.0f} deg {v:+.2e}" for t, v in shift_by_theta.items()) + f", path average {shift:+.2e}")
    out = dict(wl=wl, phase_integral=phase_integral, semi_analytic=semi_analytic, n_path=n_path,
               curvature_shift=shift, exact=exact, n_model=n_model, n_residual=n_residual)

    # Meep's grid error, from the Bloch cells (needs no bend run).
    bloch_rows = [r for r in load_jsonl(bloch) if r.get("materials", "constant") == materials] if bloch else []
    if bloch_rows:
        dn_fits, dn_raw = grid_error(bloch_rows, exact)
        tm_fits, tm_raw = grid_error(bloch_rows, mpb_exact(mpb_rows, "n2", materials=materials), pol="tm")
        for t, (w, dn, spread) in sorted(dn_raw.items()):
            say(f"  Meep dn TE0 {t:6.2f} deg: " + ", ".join(f"{a:.4f} {b:+.3e}" for a, b in zip(w, dn)) +
                (f" (offset spread {spread:.1e})" if spread else ""))
        for t, (w, dn, _) in sorted(tm_raw.items()):
            say(f"  Meep dn TM0 {t:6.2f} deg: " + ", ".join(f"{a:.4f} {b:+.3e}" for a, b in zip(w, dn)))
        if len(dn_fits) >= 3:
            dn_model, dn_residual = angular_model(dn_fits, min(terms, len(dn_fits)))
            dn_path = np.array([path_average(lambda th: dn_model(th, w)) for w in wl])
            grid_correction = k0 * dn_path * LENGTH
            say(f"  path-averaged dn {np.interp(1.55, wl, dn_path):+.3e} at 1.55 um = "
                f"{np.interp(1.55, wl, grid_correction):.3f} rad; cos fit residual {dn_residual:.1e} = "
                f"{2 * np.pi / 1.55 * dn_residual * LENGTH:.3f} rad")
            # Model uncertainty: the same path average with the cos series through all headings (as many terms as
            # headings, i.e. interpolating), against the least-squares series above.
            interp_model, _ = angular_model(dn_fits, len(dn_fits))
            dn_path_interp = np.array([path_average(lambda th: interp_model(th, w)) for w in wl])
            say(f"  with {len(dn_fits)} terms (interpolating) the correction is "
                f"{np.interp(1.55, wl, k0 * dn_path_interp * LENGTH):.3f} rad at 1.55 um")
            out.update(grid_correction=grid_correction, dn_path=dn_path, dn_fits=dn_fits, dn_raw=dn_raw,
                       tm_raw=tm_raw, dn_model=dn_model, dn_residual=dn_residual,
                       grid_correction_interpolating=k0 * dn_path_interp * LENGTH)
        else:
            say(f"  grid correction needs at least three headings, have {sorted(dn_fits)}")
    if s21 is None:
        return out
    if "grid_correction" not in out:
        raise SystemExit("a Meep phase needs the grid correction: give the Bloch-cell results (bloch=...)")

    # Whole turns: the corrected phase's from the phase integral (the correction itself is ~3 rad, so the raw phase
    # can sit near half a turn off); the raw phase keeps the same turns.
    i0 = int(np.argmin(np.abs(wl - 1.55)))
    phi_meep = np.unwrap(np.angle(s21))
    phi_meep += 2 * np.pi * np.round((phase_integral[i0] - (phi_meep[i0] - out["grid_correction"][i0])) / (2 * np.pi))
    out.update(s21_meep=s21, phi_meep=phi_meep, phi_corrected=phi_meep - out["grid_correction"])
    return out
