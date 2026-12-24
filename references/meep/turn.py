"""FDTD reference for the EME's mode conversion: the 180 degree turn, TE0 in, TE0 / TM0 / band 3 out.

The turn is the 90 degree bend and its mirror image joined at the arc ends (fdtd.platform.turn), so both ends are
straight and both ports use Meep's straight-mode decomposition, which tells TE0, TM0 and TE1 apart. At R = 30 um the
turn converts several percent of TE0 to TM0, which makes it a sensitive test of the EME's coupling. Everything else
follows the R = 100 um bend run (bend.py): the ridge rendered with triangle-mesh sidewalls, subpixel tol 1e-3 / maxeval
1e4, constant indices at 1.55 um (tfln_bend.materials), 4 um of buffer around the turn. Meep's grid dispersion puts
TE0 and TM0 ~1e-3 too close in index at 30 px/um, which biases the conversion, so the run is repeated at 20, 30 and 40
px/um and extrapolated in resolution (analysis/turn30.py).

With --dispersive the media are the Lorentzian band fits for the run's own band (wl-min to wl-max); the EME's
--materials fit --fit-band WL_MIN WL_MAX uses the identical permittivities. Dispersive runs need --boundary absorber:
a PML is unstable in these anisotropic dispersive media.

    mpirun -np N python turn.py --radius 30 --resolution 30 --out runs/meep/turn_R30_res30.npz

analysis/turn30.py reads runs/meep/turn_R30_res<r>.npz (x-cut), turn_R30_control_res<r>.npz (--ln-index of the
control crystal) and turn_R30_dispersive_res<r>.npz (--dispersive --boundary absorber). The biaxial film's runs
(--biaxial) are turn_R30_biaxial_res<r>.npz.

The source launches the mode profile of its centre frequency, the mean of 1/wl-min and 1/wl-max, at all frequencies.
Away from the centre it therefore also launches the other guided modes (source_modes.py), and the powers depend slightly
on the centre. Runs at 20 px/um with the source centred at 1.45 and 1.60 um and the same bandwidth measure this for
analysis/biaxial_turn.py and, without --biaxial (turn_R30_source1.60_res20.npz), for analysis/source_modes.py:

    --wl-min 1.3882 --wl-max 1.5176 --num-freqs 80 --out runs/meep/turn_R30_biaxial_source1.45_res20.npz
    --wl-min 1.525 --wl-max 1.6827 --num-freqs 80 --out runs/meep/turn_R30_biaxial_source1.60_res20.npz
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tfln_bend import biaxial, materials as mat  # noqa: E402

_N1550 = mat.constant_indices(1.55)
LN_INDEX = mat.ln_xcut(_N1550)
OXIDE_INDEX = _N1550["box"]
CLADDING_INDEX = _N1550["cvd"]
BUFFER = 4.0           # um between the turn's waveguide and the boundary layers, as bend_sim.py's LUMERICAL_SIM_BUFFER
OUTPUT_BANDS = [1, 2, 3]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--radius", type=float, default=30.0)
    parser.add_argument("--resolution", type=float, default=30.0)
    parser.add_argument("--wl-min", type=float, default=1.45)
    parser.add_argument("--wl-max", type=float, default=1.60)
    parser.add_argument("--num-freqs", type=int, default=76)
    parser.add_argument("--decay-threshold", type=float, default=1e-5)
    parser.add_argument("--ln-index", type=float, nargs=3, default=list(LN_INDEX),
                        help="LN indices along chip (x, y, z); default x-cut (extraordinary along y). "
                             "n_o n_o n_e puts the crystal axis vertical (z-cut): isotropic in the plane")
    parser.add_argument("--biaxial", action="store_true",
                        help="the biaxial test film of tfln_bend.biaxial (KNbO3, all six tensor elements nonzero) in "
                             "place of LN, constant indices. Its guided modes are hybrid: bands 1, 2, 3 are its modes in "
                             "order of falling index, not TE0, TM0, TE1")
    parser.add_argument("--dispersive", action="store_true",
                        help="the Lorentzian band fits for wl-min to wl-max instead of constant indices")
    parser.add_argument("--boundary", choices=("pml", "absorber"), default="pml")
    parser.add_argument("--shift-pixels", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("DX", "DY", "DZ"),
                        help="move the structure and its ports by DX, DY, DZ pixels against the Yee lattice (a "
                             "grid-alignment test; Meep smooths only eps_inf of dispersive media). Meep anchors the "
                             "lattice to the origin whatever the cell size (grid_volume::icenter rounds down to whole "
                             "pixels), so padding both sides of the cell only grows it; this pads one side by twice "
                             "the shift, which sim_component turns into a displacement of the geometry. The flat "
                             "interfaces (z = -0.3, 0, 0.3 um) sit on Ex/Ey points at every resolution unshifted")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plot", action="store_true", help="plot the cell first (low resolution only)")
    parser.add_argument("--no-run", action="store_true", help="set up only (checks the cell and the ports)")
    args = parser.parse_args()
    if args.biaxial:
        if args.dispersive:
            parser.error("--biaxial has constant indices only")
        args.ln_index = biaxial.chip_tensor().tolist()

    import meep as mp
    from fdtd.platform import (BASE_WIDTH as RING_BASE_WIDTH, TFLNLayerMap, background_layer, constant_media,
                               dispersive_media, layer_stack, layer_stack_height, turn, unpatterned_layers)
    from fdtd.sparams import sim_component
    if mp.am_master():
        mp.verbosity(1)

    comp, path_len = turn(args.radius, RING_BASE_WIDTH)
    bbox = comp.bbox()
    half_width = RING_BASE_WIDTH / 2
    # (low/bottom pad, high/top pad) in um per axis: twice the shift on the side it moves away from
    pads = [(max(2 * s, 0.0) / args.resolution, max(-2 * s, 0.0) / args.resolution) for s in args.shift_pixels]
    materials = dispersive_media(args.wl_min, args.wl_max) if args.dispersive else constant_media(args.ln_index)
    wavelengths = np.linspace(args.wl_min, args.wl_max, args.num_freqs)
    start = time.time()
    # The bounding box already reaches half a waveguide width past the guide on the outer sides, so those margins
    # are half a width smaller; the ports' straight extensions run out through the left margin.
    sparams = sim_component(comp=comp, active_comp_size=(bbox.width(), bbox.height()),
                            optical_port_layer=TFLNLayerMap.ETCHED_LAYER,
                            xmargin_left=BUFFER + pads[0][0], xmargin_right=BUFFER - half_width + pads[0][1],
                            ymargin_bot=BUFFER - half_width + pads[1][0], ymargin_top=BUFFER - half_width + pads[1][1],
                            zmargin_bot=pads[2][0], zmargin_top=pads[2][1],
                            layer_stack=layer_stack, unpatterned_layers=unpatterned_layers,
                            background_layer=background_layer, materials=materials,
                            layer_stack_thickness=layer_stack_height, sim_is_3d=True,
                            freq_points=1 / wavelengths, use_subpixel_smoothing=True, subpixel_tol=1e-3,
                            subpixel_maxeval=10000, is_dispersive=args.dispersive, boundary_type=args.boundary,
                            bands={"o1": [1], "o2": OUTPUT_BANDS}, resolution=args.resolution,
                            symmetry_dict={("o1", "o1"): [], ("o1", "o2"): []},
                            decay_threshold=args.decay_threshold, reflection_subtraction=False,
                            plot=args.plot, plot_cross_section_points=mp.Vector3(0, 0, 0.15), run=not args.no_run)
    if args.no_run or not mp.am_master():
        return
    s21 = np.asarray(sparams[(("o1", "o2"), 1)])          # (output bands, frequencies)
    s11 = np.asarray(sparams[(("o1", "o1"), 1)])[0]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, wavelengths=wavelengths, s21=s21, s11=s11, output_bands=np.array(OUTPUT_BANDS),
             radius=args.radius, resolution=args.resolution, path_length=path_len,
             settings=json.dumps(dict(vars(args), out=str(args.out), oxide_index=OXIDE_INDEX,
                                      cladding_index=CLADDING_INDEX, buffer=BUFFER)),
             seconds=time.time() - start)
    power = np.abs(s21) ** 2
    for w in (args.wl_min, 1.5, 1.55, args.wl_max):
        i = int(np.argmin(np.abs(wavelengths - w)))
        print(f"RESULT {wavelengths[i]:.4f} um: " + ", ".join(f"band {b} {power[k, i]:.3e}"
                                                             for k, b in enumerate(OUTPUT_BANDS)) +
              f"; |S11|^2 {abs(s11[i]) ** 2:.1e}", flush=True)
    print(f"saved {args.out} after {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
