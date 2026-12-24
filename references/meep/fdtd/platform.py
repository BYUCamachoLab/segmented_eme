"""The TFLN platform for the FDTD references: the gdsfactory layer stack, the Meep media, and the bend's layout.

Layer stack (z = 0 at the slab top): buried oxide below z = -0.3 um, a 0.3 um LN slab, the 0.3 um etched LN layer
(ridges drawn at their base width, sidewalls 55 degrees from the horizontal), and the oxide cladding, which becomes
Meep's default material. Materials come from tfln_bend.materials: constant indices at one wavelength, or the Lorentzian
band fit for dispersive runs. LN is x-cut, extraordinary axis along y.
"""
import numpy as np
import gdsfactory as gf
import meep as mp
from gdsfactory.technology import LayerLevel, LayerMap, LayerStack

from tfln_bend import materials as mat
from tfln_bend.cells import ETCH_DEPTH, SIDEWALL_ANGLE, SLAB_THICKNESS, TOP_WIDTH

gf.gpdk.PDK.activate()


# Layer tuples, as the media dicts are keyed (fdtd.geometry looks media up by layer tuple).
BURIED_OXIDE, SUBSTRATE, ETCHED_LAYER, CVD_OXIDE = (1, 0), (2, 0), (3, 0), (4, 0)


class TFLNLayerMap(LayerMap):
    BURIED_OXIDE = (1, 0)
    SUBSTRATE = (2, 0)          # the unetched LN slab
    ETCHED_LAYER = (3, 0)       # the ridges
    CVD_OXIDE = (4, 0)          # the cladding


layer_stack = LayerStack(layers=dict(
    buried_oxide=LayerLevel(layer=TFLNLayerMap.BURIED_OXIDE, thickness=-np.inf, zmin=-SLAB_THICKNESS, mesh_order=2),
    substrate=LayerLevel(layer=TFLNLayerMap.SUBSTRATE, thickness=SLAB_THICKNESS, zmin=-SLAB_THICKNESS, mesh_order=1),
    etched_layer=LayerLevel(layer=TFLNLayerMap.ETCHED_LAYER, thickness=ETCH_DEPTH, zmin=0, mesh_order=1,
                            sidewall_angle=90 - SIDEWALL_ANGLE, width_to_z=1),
    cvd_oxide=LayerLevel(layer=TFLNLayerMap.CVD_OXIDE, thickness=np.inf, zmin=0, mesh_order=2, background=True),
))
# Levels simulated as slabs across the whole cell; the cladding is Meep's default material instead.
unpatterned_layers = ["buried_oxide", "substrate", "cvd_oxide"]
background_layer = "cvd_oxide"
layer_stack_height = SLAB_THICKNESS + ETCH_DEPTH

# The ridge's base width, at which it is drawn (the stack tapers it inward going up).
BASE_WIDTH = TOP_WIDTH + 2 * ETCH_DEPTH / np.tan(np.radians(SIDEWALL_ANGLE))


def constant_media(ln_index=None, wavelength: float = 1.55) -> dict:
    """{layer: mp.Medium} with constant indices at `wavelength`; ln_index overrides LN's: (n_x, n_y, n_z), or a 3 x 3
    permittivity tensor in the chip frame for a crystal in any orientation (tfln_bend.biaxial)."""
    n = mat.constant_indices(wavelength)
    film = np.asarray(ln_index if ln_index is not None else mat.ln_xcut(n), dtype=float)
    if film.ndim == 2:
        ln = mp.Medium(epsilon_diag=mp.Vector3(*np.diag(film)),
                       epsilon_offdiag=mp.Vector3(film[0, 1], film[0, 2], film[1, 2]))
    else:
        ln = mp.Medium(epsilon_diag=mp.Vector3(*np.square(film)))
    return {BURIED_OXIDE: mp.Medium(index=n["box"]), SUBSTRATE: ln, ETCHED_LAYER: ln, CVD_OXIDE: mp.Medium(index=n["cvd"])}


def dispersive_media(wl_min: float = 1.5, wl_max: float = 1.6) -> dict:
    """{layer: mp.Medium} with the Lorentzian band fits of tfln_bend.materials.band_fit for wl_min-wl_max (um)."""
    fit = mat.band_fit(wl_min, wl_max)
    lo, hi = fit["range"]
    pole_freqs = [1 / p for p in fit["poles"]]
    freq_range = mp.FreqRange(min=1 / hi, max=1 / lo)

    def medium(eps_xyz, sigmas_xyz):
        return mp.Medium(epsilon_diag=mp.Vector3(*eps_xyz),
                         E_susceptibilities=[mp.LorentzianSusceptibility(frequency=f, gamma=0, sigma_diag=mp.Vector3(*s))
                                             for f, s in zip(pole_freqs, sigmas_xyz)],
                         valid_freq_range=freq_range)

    def isotropic(name):
        eps, s_uv, s_ir, _ = fit[name]
        return medium((eps,) * 3, [(s_uv,) * 3, (s_ir,) * 3])

    (eps_o, uv_o, ir_o, _), (eps_e, uv_e, ir_e, _) = fit["ln_o"], fit["ln_e"]
    ln = medium((eps_o, eps_e, eps_o), [(uv_o, uv_e, uv_o), (ir_o, ir_e, ir_o)])
    return {BURIED_OXIDE: isotropic("box"), SUBSTRATE: ln, ETCHED_LAYER: ln, CVD_OXIDE: isotropic("cvd")}


def mixed_bend_points(radius: float, npoints: int = 80) -> np.ndarray:
    """Centreline of the 90 degree bend (tfln_bend.geometry describes it analytically): the first half of a p = 0.5
    Euler bend, which ramps the curvature from 0 to 1/radius over 22.5 degrees and holds it to 45 degrees, then a
    45 degree circular arc. Returns (N, 2) points in um from the origin, heading +x."""
    euler_points = gf.path.euler(radius=radius, angle=90, p=0.5, npoints=npoints).points
    # The symmetric Euler bend has turned 45 degrees halfway along its length.
    segment_lengths = np.linalg.norm(np.diff(euler_points, axis=0), axis=1)
    arc_length = np.concatenate([[0], np.cumsum(segment_lengths)])
    midpoint = int(np.argmin(np.abs(arc_length - arc_length[-1] / 2)))
    euler_half = euler_points[:midpoint + 1]
    end_heading = np.degrees(np.arctan2(*(euler_half[-1] - euler_half[-2])[::-1]))
    if abs(end_heading - 45) > 2:
        raise ValueError(f"The Euler half ends heading {end_heading:.2f} degrees instead of about 45. "
                         "Use an npoints that gives the Euler bend a point at its midpoint.")
    arc_points = gf.path.arc(radius=radius, angle=45, start_angle=-45, npoints=npoints).points
    arc_points = arc_points - arc_points[0] + euler_half[-1]
    points = np.concatenate([euler_half, arc_points[1:]], axis=0)
    return points - points[0]


def _centred(points: np.ndarray, width: float, orientations: tuple):
    """A component of the extruded path, centred on the origin, with ports o1 and o2 at its ends."""
    xs = gf.cross_section.strip(width=width, layer=TFLNLayerMap.ETCHED_LAYER)
    component = gf.Component()
    ref = component.add_ref(gf.path.extrude(gf.Path(points), cross_section=xs))
    center = ref.bbox().center()
    ref.move(origin=(center.x, center.y), destination=(0, 0))
    shift = np.array([center.x, center.y])
    # Ports added by hand so their orientations are exact (the path's end chords are a fraction of a degree off).
    for name, point, angle in (("o1", points[0], orientations[0]), ("o2", points[-1], orientations[1])):
        component.add_port(name=name, center=tuple(point - shift), width=width, orientation=angle,
                           layer=TFLNLayerMap.ETCHED_LAYER)
    return component


@gf.cell
def _bend_cell(radius: float, width: float) -> gf.Component:
    return _centred(mixed_bend_points(radius), width, (180, 90))


def bend(radius: float = 100.0, width: float = BASE_WIDTH):
    """The 90 degree bend, centred: o1 faces -x at the straight end, o2 faces +y at the circular end. Returns
    (component, (width, height) of its bounding box).

    The bend is a cached gdsfactory cell, as in the paper's runs; gdsfactory then snaps the port centres to its 1 nm
    grid (o1 at x = -69.940 instead of -69.9395 um for R = 100 um). The turn below is not cached and keeps exact port
    centres, also as in the paper's runs. Either way the port planes move by under 1 nm and the structure not at
    all, but with the cell the bend reproduces the paper's run bit for bit."""
    component = _bend_cell(radius, width)
    box = component.bbox()
    return component, (box.width(), box.height())


def turn(radius: float = 30.0, width: float = BASE_WIDTH):
    """The 180 degree turn (the bend and its mirror image joined at the arc ends), centred, both ports facing -x.
    Returns (component, path length in um)."""
    half = mixed_bend_points(radius)
    mirrored = np.column_stack([half[::-1, 0], 2 * half[-1, 1] - half[::-1, 1]])
    points = np.concatenate([half, mirrored[1:]])
    length = float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
    return _centred(points, width, (180, 180)), length
