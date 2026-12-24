"""What the source of the FDTD turn launches: a 3 um straight guide with the turn's input cross-section and heading, band 1
in, bands 1-3 out, otherwise the settings of turn.py. Meep's eigenmode source has the mode profile of its centre frequency,
so at other frequencies it also launches the other guided modes. In x-cut LN that part vanishes with the grid step
(symmetry forbids it in the exact guide); in the biaxial film it is a property of the modes and stays.

    mpirun -np 16 python source_modes.py --out runs/meep/source_modes_xcut_centre1.52_res20.npz
    mpirun -np 16 python source_modes.py --wl 1.525 1.6827 --out runs/meep/source_modes_xcut_centre1.60_res20.npz

and the first with --resolution 30 (32 ranks) and 40 (64 ranks); all of them with --biaxial for the biaxial film. 6 to 35
minutes each. analysis/source_modes.py reads them.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tfln_bend import biaxial, materials as mat  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--biaxial", action="store_true")
ap.add_argument("--length", type=float, default=3.0)
ap.add_argument("--wl", type=float, nargs=2, default=(1.45, 1.60))
ap.add_argument("--resolution", type=float, default=20)
ap.add_argument("--out", required=True)
a = ap.parse_args()

import meep as mp
from fdtd.platform import (BASE_WIDTH, TFLNLayerMap, _centred, background_layer, constant_media, layer_stack,
                           layer_stack_height, unpatterned_layers)
from fdtd.sparams import sim_component

n = mat.constant_indices(1.55)
index = biaxial.chip_tensor().tolist() if a.biaxial else mat.ln_xcut(n)
comp = _centred(np.array([[0.0, 0.0], [a.length / 2, 0.0], [a.length, 0.0]]), BASE_WIDTH, (180, 0))
wl = np.linspace(*a.wl, 31)
box = comp.bbox()
s = sim_component(comp=comp, active_comp_size=(box.width(), box.height()), optical_port_layer=TFLNLayerMap.ETCHED_LAYER,
                  xmargin_left=1.5, xmargin_right=1.5, ymargin_bot=4 - BASE_WIDTH / 2, ymargin_top=4 - BASE_WIDTH / 2,
                  zmargin_bot=0, zmargin_top=0, layer_stack=layer_stack, unpatterned_layers=unpatterned_layers,
                  background_layer=background_layer, materials=constant_media(index),
                  layer_stack_thickness=layer_stack_height, sim_is_3d=True, freq_points=1 / wl,
                  use_subpixel_smoothing=True, subpixel_tol=1e-3, subpixel_maxeval=10000, is_dispersive=False,
                  boundary_type="pml", bands={"o1": [1], "o2": [1, 2, 3]}, resolution=a.resolution,
                  symmetry_dict={("o1", "o1"): [], ("o1", "o2"): []}, decay_threshold=1e-6,
                  reflection_subtraction=False, plot=False, run=True)
if mp.am_master():
    np.savez(a.out, wl=wl, s21=np.asarray(s[(("o1", "o2"), 1)]), s11=np.asarray(s[(("o1", "o1"), 1)])[0])
    print("saved", a.out)
