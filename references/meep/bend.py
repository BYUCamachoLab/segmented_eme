"""FDTD reference for the R = 100 um bend: TE0 in at the straight end, TE0 / TM0 / TE1 out at the bent end.

The 90 degree bend (fdtd.platform.bend) is simulated whole, with 4 um of buffer around it, at 30 px/um, from 1.50 to
1.60 um in 100 points. The output port lies inside the circular arc, so its monitor is decomposed into the modes of
the bent guide (fdtd.bent_ports) rather than Meep's straight modes, which would miss the bend's outward-shifted
profile. Constant indices at 1.55 um (tfln_bend.materials) with PML, or with --dispersive the Lorentzian band fits
for 1.50-1.60 um with Meep's Absorber (a PML is unstable in these anisotropic dispersive media).

Meep's grid dispersion shifts the transmission phase by several radians at this resolution; bloch_cells.py measures it
and analysis/reference_phase.py removes it.

The transmitted power depends on the resolution as well: the grid error of the TE0-TM0 index gap changes the
conversion, and the bent port reads the power in its modes slightly low. Runs at 20 and 10 px/um are for extrapolating
the power and the phase (analysis/fdtd_resolution.py).

Output (.npz): wavelengths (um), s21 and s11 of TE0 (complex), s21_bands (output bands x wavelengths; its first row is
s21), the net power through both port planes over the power of the incident TE0 (flux_o1, flux_o2), and the settings.
The two runs at 30 px/um were made before s21_bands and the fluxes were added and hold s21 and s11 only.

    mpirun -np N python bend.py --radius 100 --resolution 30 --out runs/meep/bend_R100_res30.npz
    mpirun -np N python bend.py --radius 100 --resolution 30 --dispersive --out runs/meep/bend_R100_dispersive_res30.npz
    mpirun -np N python bend.py --radius 100 --resolution 20 --out runs/meep/bend_R100_res20.npz
    mpirun -np N python bend.py --radius 100 --resolution 10 --out runs/meep/bend_R100_res10.npz

(the file names analysis/bend100.py and analysis/fdtd_resolution.py read)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

BUFFER = 4.0            # um between the bend and the boundary layers
NUM_FREQS = 100
OUTPUT_BANDS = [1, 2, 3]    # TE0, TM0, TE1 of the bent guide at o2, in this order from 1.50 to 1.60 um
SUBPIXEL_TOL = 1e-3
SUBPIXEL_MAXEVAL = 10000


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--radius", type=float, default=100.0)
    parser.add_argument("--resolution", type=float, default=30.0)
    parser.add_argument("--wl-min", type=float, default=1.5)
    parser.add_argument("--wl-max", type=float, default=1.6)
    parser.add_argument("--dispersive", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import meep as mp
    from fdtd.platform import (BASE_WIDTH, TFLNLayerMap, background_layer, bend, constant_media, dispersive_media,
                               layer_stack, layer_stack_height, unpatterned_layers)
    from fdtd.sparams import sim_component
    if mp.am_master():
        mp.verbosity(2)

    wavelengths = np.linspace(args.wl_min, args.wl_max, NUM_FREQS)
    component, size = bend(radius=args.radius, width=BASE_WIDTH)
    # o2 sits where the arc ends; its circle's centre is one radius to its left (-x).
    o2_x, o2_y = component.ports["o2"].center
    half_width = BASE_WIDTH / 2
    start = time.time()
    fluxes = {}
    sparams = sim_component(comp=component, active_comp_size=size, optical_port_layer=TFLNLayerMap.ETCHED_LAYER,
                            xmargin_left=BUFFER, xmargin_right=BUFFER - half_width, ymargin_bot=BUFFER - half_width,
                            ymargin_top=BUFFER, layer_stack=layer_stack, unpatterned_layers=unpatterned_layers,
                            background_layer=background_layer,
                            materials=dispersive_media(args.wl_min, args.wl_max) if args.dispersive else constant_media(),
                            layer_stack_thickness=layer_stack_height, sim_is_3d=True, freq_points=1 / wavelengths,
                            use_subpixel_smoothing=True, subpixel_tol=SUBPIXEL_TOL, subpixel_maxeval=SUBPIXEL_MAXEVAL,
                            is_dispersive=args.dispersive, boundary_type="absorber" if args.dispersive else "pml",
                            bands={"o1": [1], "o2": OUTPUT_BANDS}, resolution=args.resolution,
                            # Only o1 is excited; S12 = S21 by reciprocity.
                            symmetry_dict={("o1", "o1"): [], ("o1", "o2"): []},
                            bent_ports={"o2": (o2_x - args.radius, o2_y)}, decay_threshold=1e-4,
                            reflection_subtraction=False, fluxes=fluxes)
    if not mp.am_master():
        return
    s21 = np.asarray(sparams[(("o1", "o2"), 1)])          # (output bands, frequencies)
    s11 = np.asarray(sparams[(("o1", "o1"), 1)])[0]
    flux_o1, flux_o2 = fluxes[(("o1", "o1"), 1)], fluxes[(("o1", "o2"), 1)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, wavelengths=wavelengths, s21=s21[0], s11=s11, s21_bands=s21, output_bands=np.array(OUTPUT_BANDS),
             flux_o1=flux_o1, flux_o2=flux_o2, radius=args.radius, resolution=args.resolution,
             settings=json.dumps(dict(vars(args), out=str(args.out), buffer=BUFFER)), seconds=time.time() - start)
    power = np.abs(s21) ** 2
    for i in (0, NUM_FREQS // 2, NUM_FREQS - 1):
        print(f"RESULT {wavelengths[i]:.4f} um: " + ", ".join(f"band {b} {power[k, i]:.5e}"
                                                             for k, b in enumerate(OUTPUT_BANDS)) +
              f"; sum {power[:, i].sum():.5f}, flux o2/o1 {flux_o2[i] / flux_o1[i]:.5f}; |S11|^2 {abs(s11[i]) ** 2:.1e}",
              flush=True)
    print(f"saved {args.out} after {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
