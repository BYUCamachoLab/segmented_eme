"""The R = 30 um turn (a full 180 degree racetrack bend): seg_eme against Meep, for TE0 -> TM0 conversion and the power
in no guided mode, in four cases:

    x-cut            full tensor, constant indices       seg_eme turn30_constant_full      Meep turn_R30_res*
    diagonal model   x-cut without eps_su (arithmetic)   seg_eme turn30_constant_arithmetic (compared with x-cut Meep)
    control crystal  in-plane isotropic at n_e           seg_eme turn30_control           Meep turn_R30_control_res*
    dispersive       x-cut, Lorentzian band fit          seg_eme turn30_fit_full          Meep turn_R30_dispersive_res*

The control crystal keeps x-cut's small TE0-TM0 gap at the ports but has no eps_su at any heading, so the diagonal
cells are exact for it: any gap to Meep there is numerical.

seg_eme: the bidirectional projection cascade (tfln_bend.run_bend's 'project' budget), extrapolated in cells as
2 P(240) - P(120) at each mesh (per wavelength: the peak moves < 1 nm between 120 and 240 cells), then in mesh as
P(10 nm) + [P(10 nm) - P(20 nm)] / 3 where both meshes exist. 'missing' is the power in neither TE0, TM0 nor another
bound mode (Meep's convention: its port reads three guided bands, and radiation modes count as missing).

Meep: extrapolated in resolution through its two highest resolutions, P_inf + a / res^2.

The mesh and resolution steps move the TM0 fringe in wavelength (Meep 5-6 nm between 30 and 40 px/um, seg_eme 4-5 nm
between 20 and 10 nm), so both are peak-aligned (common.aligned_limit): the peak's position and height are
extrapolated from the two discretizations' peaks (a parabola through the top three points of each), and the
spectra are extrapolated after shifting each so its peak sits at the extrapolated position. Where the shift takes a
spectrum past its data (the long-wavelength end) the extrapolated spectrum is NaN.

Peaks are taken in 1.50-1.60 um (PEAK_BAND). Below it, TE0 and TM0 approach degeneracy at the ports (MPB: the gap at
heading 0 falls from 0.018 at 1.60 um to 0.007 at 1.50 um and closes near 1.44 um), so near 1.45 um the small eps_su
of the ramps mixes nearly degenerate modes and both seg_eme (120 against 240 cells) and Meep (20/30/40 px/um) become
sensitive to their discretization.

    python -m analysis.turn30            ->  data/turn30.npz
"""
import numpy as np

from .common import (DATA, aligned_limit, cells_limit, column, mesh_limit, meep_turn, parabola_peak,
                     resolution_limit, seg_eme_files, seg_eme_spectrum)

CASES = {"xcut": ("turn30_constant_full", "turn_R30"),
         "diagonal": ("turn30_constant_arithmetic", "turn_R30"),
         "control": ("turn30_control", "turn_R30_control"),
         "dispersive": ("turn30_fit_full", "turn_R30_dispersive")}
CELLS = (120, 240)
MESH = ("0.02", "0.01")
QUANTITIES = ("te0", "tm0", "missing", "others")
PEAK_BAND = (1.50, 1.60)


def seg_eme(family):
    """{mesh: (wl, {quantity: cells-extrapolated array})} and {(cells, mesh): spectrum}."""
    raw, ext = {}, {}
    for h in MESH:
        for n in CELLS:
            files = seg_eme_files(family, n, h)
            if files:
                sp = seg_eme_spectrum(files, "bidirectional")
                raw[(n, h)] = {w: dict(b, missing=b["radiated"], others=b["bound_others"]) for w, b in sp.items()}
        if (CELLS[0], h) in raw and (CELLS[1], h) in raw:
            a, b = raw[(CELLS[0], h)], raw[(CELLS[1], h)]
            wl = np.array(sorted(set(a) & set(b)))
            ext[h] = (wl, {q: cells_limit(column(a, wl, q), column(b, wl, q)) for q in QUANTITIES})
    return ext, raw


def main():
    out = {}
    for case, (family, meep_name) in CASES.items():
        ext, raw = seg_eme(family)
        meep = meep_turn(meep_name)
        print(f"\n== {case}: seg_eme {family} " + ", ".join(f"{k}: {len(v)}" for k, v in sorted(raw.items())) +
              f"; Meep {meep_name} at {list(meep)} px/um")
        if MESH[0] not in ext:
            print("  no cell extrapolation at 20 nm yet")
            continue
        wl20, p20 = ext[MESH[0]]
        peaks = {f"{n} cells, {1000 * float(h):.0f} nm": parabola_peak(sorted(sp), column(sp, sorted(sp), "tm0"),
                                                                       *PEAK_BAND)
                 for (n, h), sp in sorted(raw.items(), key=lambda kv: (kv[0][1], kv[0][0]), reverse=True)}
        peaks["20 nm, cells -> inf"] = parabola_peak(wl20, p20["tm0"], *PEAK_BAND)
        best_wl, best, label = wl20, p20, "cells -> inf, 20 nm"
        if MESH[1] in ext:
            wl10, p10 = ext[MESH[1]]
            peaks["10 nm, cells -> inf"] = parabola_peak(wl10, p10["tm0"], *PEAK_BAND)
            x20, x10 = peaks["20 nm, cells -> inf"], peaks["10 nm, cells -> inf"]
            best_wl = np.array(sorted(set(wl20) & set(wl10)))
            best, _ = aligned_limit(mesh_limit, dict(p20, wl=wl20), dict(p10, wl=wl10), x20[0], x10[0], best_wl,
                                    QUANTITIES)
            label = "cells and mesh -> inf"
            peaks[label] = tuple(float(mesh_limit(x20[k], x10[k])) for k in (0, 1))
            peaks["  check: aligned seg_eme curve"] = parabola_peak(best_wl, best["tm0"], *PEAK_BAND)
        else:
            peaks[label] = peaks["20 nm, cells -> inf"]
        meep_peaks = {r: parabola_peak(m["wl"], m["tm0"], *PEAK_BAND) for r, m in meep.items()}
        res = sorted(meep)
        meep_check = None
        if len(res) >= 2:
            r1, r2 = res[-2:]
            meep_peak_inf = tuple(float(resolution_limit(meep_peaks[r1][k], meep_peaks[r2][k], r1, r2)) for k in (0, 1))
            meep_inf, _ = aligned_limit(lambda a, b: resolution_limit(a, b, r1, r2), meep[r1], meep[r2],
                                        meep_peaks[r1][0], meep_peaks[r2][0], meep[r2]["wl"], ("tm0", "missing", "te0"))
            meep_check = parabola_peak(meep[r2]["wl"], meep_inf["tm0"], *PEAK_BAND)
        else:
            r1 = r2 = res[-1] if res else None
            meep_inf = {q: meep[r2][q] for q in ("tm0", "missing", "te0")} if res else {}
            meep_peak_inf = meep_peaks.get(r2, (np.nan, np.nan))
        print("  TM0 fringe peak (um, %):")
        meep_label = f"Meep {r1}/{r2} -> inf" if r1 != r2 else f"Meep {r2} only (no extrapolation)"
        meep_rows = {**{f"Meep {r}": p for r, p in meep_peaks.items()}, meep_label: meep_peak_inf}
        if meep_check is not None:
            meep_rows["  check: aligned Meep curve"] = meep_check
        for k, (x0, h) in {**peaks, **meep_rows}.items():
            print(f"    {k:24s} {x0:.4f} {100 * h:7.3f}")
        if case != "diagonal" and np.isfinite(peaks[label][1]):
            x0, h = peaks[label]
            print(f"  seg_eme ({label}) - Meep: height {100 * (h - meep_peak_inf[1]):+.3f} points "
                  f"({100 * (h / meep_peak_inf[1] - 1):+.1f} %), position {1000 * (x0 - meep_peak_inf[0]):+.1f} nm")
        if meep_inf:
            mw = meep[r2]["wl"]
            print(f"  power in no mode (%): wl | seg_eme {label} | {meep_label} | diff")
            for k, w in enumerate(best_wl):
                i = int(np.argmin(np.abs(mw - w)))
                if not (np.isfinite(best["missing"][k]) and np.isfinite(meep_inf["missing"][i])):
                    continue
                print(f"    {w:.3f} | {100 * best['missing'][k]:6.3f} | {100 * meep_inf['missing'][i]:6.3f} | "
                      f"{100 * (best['missing'][k] - meep_inf['missing'][i]):+.3f}")
        out.update({f"{case}_wl": best_wl, **{f"{case}_{q}": best[q] for q in QUANTITIES},
                    f"{case}_wl_20nm": wl20, **{f"{case}_{q}_20nm": p20[q] for q in QUANTITIES},
                    f"{case}_peak": np.array(peaks[label]), f"{case}_extrapolation": label,
                    **{f"{case}_peak_{h}nm": np.array(peaks[f"{h} nm, cells -> inf"]) for h in (20, 10)
                       if f"{h} nm, cells -> inf" in peaks}})
        for (n, h), sp in raw.items():
            w = np.array(sorted(sp))
            out[f"{case}_raw_c{n}_f{h}_wl"] = w
            for q in ("tm0", "missing"):
                out[f"{case}_raw_c{n}_f{h}_{q}"] = column(sp, w, q)
        if case != "diagonal":
            for r, m in meep.items():
                out.update({f"{case}_meep{r}_wl": m["wl"], f"{case}_meep{r}_tm0": m["tm0"],
                            f"{case}_meep{r}_missing": m["missing"], f"{case}_meep{r}_peak": np.array(meep_peaks[r])})
            if meep_inf:
                out.update({f"{case}_meep_inf_wl": meep[r2]["wl"], f"{case}_meep_inf_tm0": meep_inf["tm0"],
                            f"{case}_meep_inf_missing": meep_inf["missing"],
                            f"{case}_meep_inf_peak": np.array(meep_peak_inf),
                            f"{case}_meep_inf_from": np.array([r1, r2])})
    DATA.mkdir(exist_ok=True)
    np.savez(DATA / "turn30.npz", **out)
    print(f"\nsaved {DATA / 'turn30.npz'}")


if __name__ == "__main__":
    main()
