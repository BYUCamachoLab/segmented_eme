"""A biaxial test film: KNbO3 (potassium niobate) in an arbitrary fixed orientation, in the ridge geometry of cells.py.

X-cut LN has one nonzero off-diagonal element in the guide's frame (eps_us). This film exercises the rest of the
tensor: KNbO3's three principal indices all differ, and the crystal is tilted so that eps_us, eps_uv and eps_vs are
all nonzero at a general heading. Its indices are close to LN's, so the ridge guides the same two modes. The
orientation is not a proposed device; it was chosen before any solve, only to have no symmetry with the chip.

Principal indices: B. Zysset, I. Biaggio and P. Gunter, J. Opt. Soc. Am. B 9, 380 (1992), 22 C, 0.40-3.4 um:
n^2 = 1 + S1 wl^2 / (wl^2 - L1^2) + S2 wl^2 / (wl^2 - L2^2) - D wl^2 (coefficients from refractiveindex.info).
"""
import numpy as np

KNBO3 = {"alpha": (1.048233, 0.2552277, 2.371045, 0.1197142, 0.01943289),
         "beta": (1.336582, 0.2581573, 2.497064, 0.1290921, 0.02517432),
         "gamma": (1.441195, 0.2727456, 2.543328, 0.1370039, 0.02845018)}

# Orientation: R = Rz(AZIMUTH) Ry(TILT) Rz(TWIST) takes the principal axes (alpha, beta, gamma) to chip coordinates.
AZIMUTH, TILT, TWIST = np.radians([35.0, 50.0, 25.0])


def principal_indices(wl: float = 1.55) -> tuple:
    w2 = wl ** 2
    return tuple(float(np.sqrt(1 + s1 * w2 / (w2 - l1 ** 2) + s2 * w2 / (w2 - l2 ** 2) - d * w2))
                 for s1, l1, s2, l2, d in KNBO3.values())


def _rz(t):
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1.0]])


def _ry(t):
    return np.array([[np.cos(t), 0, np.sin(t)], [0, 1.0, 0], [-np.sin(t), 0, np.cos(t)]])


def chip_tensor(wl: float = 1.55) -> np.ndarray:
    """The film's permittivity tensor (3 x 3, symmetric) in the chip frame (x, y in plane, z up)."""
    r = _rz(AZIMUTH) @ _ry(TILT) @ _rz(TWIST)
    return r @ np.diag(np.square(principal_indices(wl))) @ r.T
