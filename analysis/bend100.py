"""The R = 100 um bend (the 90 degree half of a 180 degree racetrack bend): seg_eme S-parameters over 1.50-1.60 um,
extrapolated in cells and mesh, against Meep with its grid dispersion removed and the semi-analytic model
(analysis/reference_phase.py).

Runs (tfln_bend.run_bend, slurm/submit_paper_runs.sh; runs/seg_eme/bend100_<materials>_<ln model>_c<N>_f<h>_w*.npz):
- full tensor, 20 nm mesh, 120 and 240 cells, 5 nm steps: extrapolated in cells as 2 P(240) - P(120) (the projection
  interfaces converge as 1/N);
- full tensor, 10 nm mesh, 120 cells, 10 nm steps: the mesh correction (4/3)[P(10 nm) - P(20 nm)] at 120 cells
  (second order), interpolated in wavelength by a cubic spline and added;
- the diagonal (arithmetic) model the same way, for what the off-diagonal eps_su does ('constant' only).

Cascade: forward-only. Equal cells make a weak grating whose Bragg order near 2 n L_cell / m ~ 1.585 um (m = 4 at 120
cells, 2 at 240) reflects ~3e-5 of TE0 in the bidirectional cascade at both cell counts, while the smooth bend
itself reflects ~1e-8. The bidirectional reflection and its phase change are printed for reference.

Phase: arg S21 (TE0 -> TE0) with the whole turns from the cells' own TE0 phase integral; compared with corrected
Meep and the semi-analytic model modulo 2 pi.

Material models (--materials): 'constant' (indices at 1.55 um; Meep runs/meep/bend_R100_res30.npz), 'table' (the
Sellmeier equations; no Meep run: the reference is the semi-analytic model with MPB's dispersive indices), 'fit'
(Meep's Lorentzian band fit; Meep runs/meep/bend_R100_dispersive_res30.npz, mesh correction from the 'table' runs,
which differ from 'fit' by ~1e-5 in n).

    python -m analysis.bend100 [--materials constant|table|fit]     ->  data/bend100_<materials>.npz
"""
import argparse

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline

from . import reference_phase as ref
from .common import DATA, RUNS, cells_limit, column, seg_eme_files, seg_eme_spectrum

KEYS = ("te0", "tm0", "bound_others", "radiated", "phi")
CELLS = (120, 240)
MESH = ("0.02", "0.01")
MEEP = {"constant": ("meep/bend_R100_res30.npz", "meep/bloch_cells.jsonl"),
        "fit": ("meep/bend_R100_dispersive_res30.npz", "meep/bloch_cells_dispersive.jsonl")}
MESH_FROM = {"constant": "constant", "table": "table", "fit": "table"}


def spectra(materials, ln_model, cascade="forward"):
    """{(cells, mesh): spectrum} of one family."""
    out = {}
    for n in CELLS:
        for h in MESH:
            files = seg_eme_files(f"bend100_{materials}_{ln_model}", n, h)
            if files:
                out[(n, h)] = seg_eme_spectrum(files, cascade)
    return out


def extrapolated(runs, mesh_runs):
    """Cells N -> inf at 20 nm plus the mesh correction. Returns (wl, final, cell-extrapolated, correction,
    (correction wavelengths, raw correction))."""
    a, b = runs[(CELLS[0], MESH[0])], runs[(CELLS[1], MESH[0])]
    wl = np.array(sorted(set(a) & set(b)))
    ext = {q: cells_limit(column(a, wl, q), column(b, wl, q)) for q in KEYS}
    ext["cells_dphi"] = column(b, wl, "phi") - column(a, wl, "phi")
    coarse, fine = mesh_runs.get((CELLS[0], MESH[0]), {}), mesh_runs.get((CELLS[0], MESH[1]), {})
    mw = np.array(sorted(set(coarse) & set(fine)))
    mc = {q: 4 / 3 * (column(fine, mw, q) - column(coarse, mw, q)) for q in KEYS}
    if len(mw) >= 4:
        corr = {q: CubicSpline(mw, mc[q])(wl) for q in KEYS}
    elif len(mw):
        corr = {q: np.polyval(np.polyfit(mw, mc[q], len(mw) - 1), wl) for q in KEYS}
    else:
        corr = {q: np.zeros_like(wl) for q in KEYS}
    final = {q: ext[q] + corr[q] for q in KEYS}
    return wl, final, ext, corr, (mw, mc)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--materials", choices=("constant", "table", "fit"), default="constant")
    args = ap.parse_args(argv)
    m = args.materials

    full = spectra(m, "full")
    mesh_runs = full if MESH_FROM[m] == m else spectra(MESH_FROM[m], "full")
    print("seg_eme runs (cells, mesh): wavelengths")
    for key, sp in sorted(full.items()):
        print(f"  full {key}: {len(sp)} ({min(sp):.3f}-{max(sp):.3f})")
    wl, final, ext, corr, (mw, mc) = extrapolated(full, mesh_runs)
    print(f"mesh correction from the '{MESH_FROM[m]}' runs at {len(mw)} wavelengths")

    diag = dict(wl=np.array([]), tm0=np.array([]), phi=np.array([]), te0=np.array([]))
    arith = spectra(m, "arithmetic")
    if (CELLS[0], MESH[0]) in arith and (CELLS[1], MESH[0]) in arith:
        dwl, dfinal, *_ = extrapolated(arith, arith)
        diag = dict(wl=dwl, **{q: dfinal[q] for q in ("tm0", "phi", "te0")})

    meep, bloch = MEEP.get(m, (None, None))
    if meep is not None and not (RUNS / meep).exists():
        print(f"no {meep} yet: comparing with the MPB models only")
        meep = None
    r = ref.references(m, meep=meep, bloch=bloch)
    have_meep = "phi_corrected" in r
    phi_meep = ref.smooth(r["wl"], r["phi_corrected"])(wl) if have_meep else np.full_like(wl, np.nan)
    phi_sa = ref.smooth(r["wl"], r["semi_analytic"])(wl)
    ng = ref.group_index(wl, final["phi"])
    ng_meep = np.interp(wl, r["wl"], ref.group_index(r["wl"], r["phi_corrected"])) if have_meep else wl * np.nan
    ng_sa = np.interp(wl, r["wl"], ref.group_index(r["wl"], r["semi_analytic"]))
    wrap = lambda x: np.angle(np.exp(1j * x))  # noqa: E731

    bid = spectra(m, "full", "bidirectional").get((CELLS[1], MESH[0]), {})
    fwd = full[(CELLS[1], MESH[0])]
    print(f"\n[{m}] full tensor, forward-only, cells -> inf + mesh correction. loss = 1 - TE0. Bidirectional cascade "
          f"at {CELLS[1]} cells: reflection and phase change (the staircase grating).")
    print(f"{'wl':>6} {'|S21|^2':>8} {'TM0':>8} {'others':>8} {'radiated':>9} | {'phi-Meep':>8} {'phi-SA':>7} "
          f"{'cells':>7} {'mesh':>7} | {'n_g':>7} {'Meep':>7} {'SA':>7} | {'R bidir':>8} {'dphi':>8} | diag TM0")
    for k, w in enumerate(wl):
        j = np.flatnonzero(np.isclose(diag["wl"], w))
        dtm = f"{diag['tm0'][j[0]]:.2e}" if j.size else "--"
        rb = (f"{bid[w]['reflected']:8.1e} {np.angle(bid[w]['s21'] / fwd[w]['s21']):+8.1e}" if w in bid
              else f"{'--':>8} {'--':>8}")
        print(f"{w:6.3f} {final['te0'][k]:8.5f} {final['tm0'][k]:8.2e} {final['bound_others'][k]:8.1e} "
              f"{final['radiated'][k]:9.2e} | {wrap(final['phi'][k] - phi_meep[k]):+8.3f} "
              f"{wrap(final['phi'][k] - phi_sa[k]):+7.3f} {ext['cells_dphi'][k]:+7.4f} {corr['phi'][k]:+7.3f} | "
              f"{ng[k]:7.4f} {ng_meep[k]:7.4f} {ng_sa[k]:7.4f} | {rb} | {dtm}")

    DATA.mkdir(exist_ok=True)
    out = DATA / f"bend100_{m}.npz"
    grid = {}
    if "dn_raw" in r:
        rows = [(t, w, d, 0) for t, (ws, ds, _) in r["dn_raw"].items() for w, d in zip(ws, ds)]
        rows += [(t, w, d, 1) for t, (ws, ds, _) in r["tm_raw"].items() for w, d in zip(ws, ds)]
        theta_fit = np.linspace(0, 90, 181)
        grid = dict(grid_theta_deg=np.array([x[0] for x in rows]), grid_wl=np.array([x[1] for x in rows]),
                    grid_dn=np.array([x[2] for x in rows]), grid_is_tm=np.array([x[3] for x in rows]),
                    grid_fit_theta_deg=theta_fit,
                    **{f"grid_fit_dn_{round(1000 * w)}": r["dn_model"](np.radians(theta_fit), w)
                       for w in (1.5, 1.55, 1.6)},
                    grid_fit_residual=r["dn_residual"], grid_correction=r["grid_correction"],
                    grid_correction_interpolating=r["grid_correction_interpolating"], grid_dn_path=r["dn_path"],
                    # The correction as it builds up along the path, at 1.55 um.
                    grid_s=ref.S_GRID, grid_heading_deg=np.degrees(ref.THETA_S),
                    grid_cumulative_1550=2 * np.pi / 1.55 * cumulative_trapezoid(
                        r["dn_model"](ref.THETA_S, 1.55), ref.S_GRID, initial=0))
    if have_meep:
        grid.update(meep_s21=r["s21_meep"], meep_phase_raw=r["phi_meep"], meep_phase_corrected=r["phi_corrected"])
    raw = {f"run_c{n}_f{h}_{q}": column(sp, sorted(sp), q) for (n, h), sp in full.items() for q in KEYS}
    raw.update({f"run_c{n}_f{h}_wl": np.array(sorted(sp)) for (n, h), sp in full.items()})
    np.savez(out, materials=m, wavelength_um=wl, s21_te0=np.sqrt(final["te0"]) * np.exp(1j * final["phi"]),
             phase=final["phi"], **{q: final[q] for q in KEYS if q != "phi"}, group_index=ng,
             cells_dphi=ext["cells_dphi"], mesh_correction_phase=corr["phi"], mesh_correction_tm0=corr["tm0"],
             mesh_wl=mw, mesh_raw_phase=mc["phi"], mesh_raw_tm0=mc["tm0"],
             diag_wavelength_um=diag["wl"], diag_tm0=diag["tm0"], diag_te0=diag["te0"], diag_phase=diag["phi"],
             meep_corrected_phase_on_wl=phi_meep, semi_analytic_phase_on_wl=phi_sa, meep_group_index_on_wl=ng_meep,
             semi_analytic_group_index_on_wl=ng_sa, reference_wl=r["wl"], phase_integral=r["phase_integral"],
             semi_analytic=r["semi_analytic"], curvature_shift=r["curvature_shift"],
             bidir_wl=np.array(sorted(bid)), bidir_reflected=column(bid, sorted(bid), "reflected"),
             **grid, **raw,
             notes="seg_eme R = 100 um 90 degree half bend, TE0 in; cells 2N - N, mesh (4/3) Richardson (cubic "
                   "spline in wavelength); forward-only cascade; phase with exp(+i beta L)")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
