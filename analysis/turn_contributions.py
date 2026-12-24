"""Where the TM0 power of the R = 30 um turn is generated: first-order coupled-mode picture of the stored EME runs.

TE0 is followed along the turn; every interface transfers a small amplitude to TM0, which then propagates to the output
with TM0's phase. The sum of these contributions over the first ramp, the arc and the second ramp shows why the
conversion has a maximum in wavelength: the two ramps contribute nearly out of phase at 1.50 um and nearly in phase at
1.60 um, where each contribution is smaller.

    python -m analysis.turn_contributions      ->  data/turn_contributions.json
"""
import json

import numpy as np

from segmented_eme import eme

from .common import DATA, seg_eme_files

FAMILY, CELLS, FINE = "turn30_constant_full", 240, "0.02"
WAVELENGTHS = (1.50, 1.52, 1.54, 1.56, 1.58, 1.60)
RAMP = 22.5     # deg, heading at the end of each clothoid ramp


def load(wavelength):
    for path in seg_eme_files(FAMILY, CELLS, FINE):
        with np.load(path) as d:
            hit = np.flatnonzero(np.isclose(d["wavelengths"], wavelength))
        if hit.size:
            return eme.load_run(path, int(hit[0]))
    raise FileNotFoundError(f"no {FAMILY} run at {wavelength} um")


def contributions(cells, ifaces, wavelength):
    """(heading of each interface in degrees, complex TM0 amplitude at the output generated there)."""
    k0 = 2 * np.pi / wavelength
    te, tm = zip(*(eme.identify(c)[:2] for c in cells))
    tm_phase = np.array([k0 * c.neff[j] * c.length for c, j in zip(cells, tm)])
    amplitude, out = 1.0 + 0j, []
    for k, iface in enumerate(ifaces):
        amplitude *= np.exp(1j * k0 * cells[k].neff[te[k]] * cells[k].length)
        s21 = (-iface.r_fb / 2).T if iface.general else ((iface.p + iface.q) / 2).T
        out.append(amplitude * s21[tm[k + 1], te[k]] * np.exp(1j * tm_phase[k + 1:].sum()))
        amplitude *= s21[te[k + 1], te[k]]
    return np.degrees([c.info["heading"] for c in cells[1:]]), np.array(out)


def main():
    rows = {}
    for wl in WAVELENGTHS:
        cells, ifaces, w, _ = load(wl)
        h, z = contributions(cells, ifaces, w)
        parts = dict(ramp1=z[h < RAMP].sum(), arc=z[(h >= RAMP) & (h <= 180 - RAMP)].sum(), ramp2=z[h > 180 - RAMP].sum())
        ref = np.angle(parts["ramp1"])
        rows[f"{wl:.2f}"] = dict({f"{k}_abs": abs(p) for k, p in parts.items()},
                                 **{f"{k}_deg": float(np.degrees(np.angle(p * np.exp(-1j * ref)))) for k, p in parts.items()},
                                 first_order=abs(z.sum()) ** 2,
                                 cascade=eme.budget(cells, eme.cascade(cells, ifaces, w, "project"))["tm0"])
        r = rows[f"{wl:.2f}"]
        print(f"{wl:.2f} um: |ramp 1| {r['ramp1_abs']:.3f}, |arc| {r['arc_abs']:.3f} at {r['arc_deg']:+.0f} deg, |ramp 2| "
              f"{r['ramp2_abs']:.3f} at {r['ramp2_deg']:+.0f} deg | first order {r['first_order']:.4f}, cascade {r['cascade']:.4f}")
    (DATA / "turn_contributions.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
