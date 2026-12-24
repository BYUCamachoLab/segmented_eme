"""Grid dispersion of the FDTD bend run, for correcting its S21 phase: n_FDTD of the straight guide at several headings.

The R = 100 um bend run (bend.py, 30 px/um) accumulates phase k_FDTD(f, theta) per um of guide, where theta is the
guide's heading relative to both the Yee grid and the LN crystal. k_FDTD differs from the true wavevector by the Yee
scheme's numerical dispersion (anisotropic: largest along the grid axes) and by the smoothed rendering of the sidewalls
(which depends on how they cross the grid), so the correction is an integral along the path:

    phi_true(f) = phi_meep(f) - 2 pi f int_0^L dn(f, theta(s)) ds,     dn = n_FDTD - n_exact

This script measures n_FDTD on the straight guide in a Bloch-periodic cell at several headings, with everything else
as in the bend run: the same gdsfactory polygons and geometry pipeline (tilted sidewalls as triangle meshes,
max_edge_len 1 um), subpixel tol 1e-3 / maxeval 1e4, the cladding as default material, and the bend run's z cell
(its port planes + 0.5 um, boundary layers above and below). n_exact comes from references/mpb/straight_index.py
(full tensor, averaged over resolutions); analysis/reference_phase.py fits dn(theta) and integrates it along the path.

A guide heading along (dx, dy) = (q, p) with integer q, p is periodic in a cell of (q, p) x m pixels: the cell holds
parallel copies of the guide, all drawn explicitly (ensure_periodicity=False), spaced about SPACING apart, which keeps
them uncoupled (the TE0 field falls ~3/um into the slab). Axis-aligned guides use a cell 2 pixels long along the
guide. For a fixed Bloch wavevector k along the guide, harminv finds the frequency f at which the FDTD supports TE0
(or TM0), so n_FDTD = |k| / f.

With --dispersive the media are the Lorentzian band fits for 1.5-1.6 um, as in the dispersive bend run (use its port
planes and boundary: --port-zspan 2.4 --boundary absorber).

    mpirun python bloch_cells.py CASE [CASE ...] --out RESULTS.jsonl [--dispersive] [--port-zspan 2.4]
        CASE = q,p:wavelength[:resolution[:offset[:pol]]], e.g. 1,0:1.55 or 2,1:1.5:30 ; offset shifts the guide
        across itself by that many pixels (axis-aligned guides cross the grid at one offset only); pol te or tm

The paper's cases (slurm/run_meep.sbatch has the sizes), each at 1.5, 1.55 and 1.6 um: the tilted cells 2,1 1,1 1,2;
the axis-aligned cells 1,0 and 0,1 at offsets 0, 0.25, 0.5 and 0.75; and TM0 in the axis-aligned cells at offsets 0
and 0.5. All rows append to one file, which analysis/reference_phase.py reads: runs/meep/bloch_cells.jsonl (constant
indices, --port-zspan 2.4) and runs/meep/bloch_cells_dispersive.jsonl (--dispersive --port-zspan 2.4 --boundary
absorber).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tfln_bend import materials as mat  # noqa: E402

_N1550 = mat.constant_indices(1.55)
LN_INDEX = mat.ln_xcut(_N1550)
OXIDE_INDEX = _N1550["box"]
CLADDING_INDEX = _N1550["cvd"]
RESOLUTION = 30
# As fdtd.sparams.sim_component: cell z = port planes + 2 boundary layers + 0.5 um, PML 0.75 x the
# centre wavelength 1 / mean(1/1.5, 1/1.6).
WL_CENTRE = 1 / ((1 / 1.5 + 1 / 1.6) / 2)
PML = 0.75 * WL_CENTRE
PORT_ZSPAN = 2.4        # um, the bend run's port planes (fdtd.sparams.default_port_zspan)
CELL_Z = PORT_ZSPAN + 2 * PML + 0.5
SUBPIXEL_TOL = 1e-3
SUBPIXEL_MAXEVAL = 10000
MAX_EDGE_LEN = 1.0
SPACING = 7.0           # um, target distance between the parallel copies of the guide
AXIAL_PIXELS = 2        # cell length along an axis-aligned guide
Z_PROBE = 0.05          # um, source and harminv point: in the LN just above the slab top
SOURCE_STEP = 0.2       # um between the phased point sources along a tilted guide (guided wavelength ~0.8 um)
DF_REL = 0.15
T_AFTER = 250.0


def parse_case(case):
    """q,p:wavelength[:resolution[:offset[:pol]]], pol 'te' (default) or 'tm'."""
    parts = case.split(":")
    q, p = (int(v) for v in parts[0].split(","))
    wl = float(parts[1])
    res = int(parts[2]) if len(parts) > 2 and parts[2] else RESOLUTION
    offset = float(parts[3]) if len(parts) > 3 and parts[3] else 0.0
    pol = parts[4] if len(parts) > 4 else "te"
    if pol not in ("te", "tm"):
        raise ValueError(f"polarization must be te or tm, got {pol!r}")
    return q, p, wl, res, offset, pol


def cell_and_lines(q, p, res):
    """Cell size (x, y) in um, the guide spacing, and the unit normal of the guides."""
    theta = math.atan2(p, q)
    normal = np.array([-math.sin(theta), math.cos(theta)])
    if p == 0 or q == 0:
        across = math.ceil(SPACING * res) / res
        along = AXIAL_PIXELS / res
        size = (along, across) if p == 0 else (across, along)
        return size, across, normal
    # Cell (q, p) x m pixels: shifting by a cell side moves the guides by c q p / hypot(p, q) across themselves,
    # one spacing with a single guide per cell.
    g = math.hypot(p, q)
    m = math.ceil(SPACING * g / (p * q) * res)
    c = m / res
    return (q * c, p * c), c * p * q / g, normal


def build(case, dispersive=False, port_zspan=PORT_ZSPAN, boundary="pml"):
    import meep as mp
    import gdsfactory as gf
    from fdtd.platform import (BASE_WIDTH as RING_BASE_WIDTH, ETCHED_LAYER, background_layer, constant_media,
                               dispersive_media, layer_stack, unpatterned_layers)
    from fdtd.geometry import get_meep_geometry_from_component, get_meep_background_material

    q, p, wl, res, offset, pol = parse_case(case)
    theta = math.atan2(p, q)
    (lx, ly), spacing, normal = cell_and_lines(q, p, res)
    direction = np.array([math.cos(theta), math.sin(theta)])
    materials = dispersive_media(1.5, 1.6) if dispersive else constant_media()
    # The bend run's boundary layers in z: PML 0.75 or meep's Absorber 1.5 centre wavelengths (dispersive runs,
    # where PML diverges).
    thick = PML if boundary == "pml" else 2 * PML
    cell_z = port_zspan + 2 * thick + 0.5

    gf.gpdk.PDK.activate()
    comp = gf.Component()
    half_len = 0.5 * math.hypot(lx, ly) + 3.0
    reach = 0.5 * (abs(lx * normal[0]) + abs(ly * normal[1])) + RING_BASE_WIDTH
    num = math.ceil(reach / spacing) + 1
    shift = offset / res
    for j in range(-num, num + 1):
        centre = (j * spacing + shift) * normal
        corners = [centre + a * half_len * direction + b * RING_BASE_WIDTH / 2 * normal
                   for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        comp.add_polygon([tuple(pt) for pt in corners], layer=ETCHED_LAYER)
    geom = get_meep_geometry_from_component(comp, layer_stack=layer_stack, materials=materials, is_3d=True,
                                            unpatterned_layers=unpatterned_layers, max_edge_len=MAX_EDGE_LEN,
                                            background_layer=background_layer, tilted_as_mesh=True)
    default_material = get_meep_background_material(layer_stack, materials, "cvd_oxide")

    f0 = 1 / wl
    # Aim near f0 with a rough TE0 index for the heading; harminv finds where the FDTD actually puts the mode.
    # TM0 (main field vertical) sits near 1.89 at every heading (MPB band 2).
    # Rough TE0 indices at 0 and 90 degrees and TM0's (the sampled wavelength follows the guess, and the analysis
    # compares with MPB at the wavelength harminv finds).
    n_guess = (1.9226582023177228 + (1.9888593573555378 - 1.9226582023177228) * math.sin(theta) ** 2) if pol == "te" else 1.9115593573555376
    k = n_guess * f0
    probe = mp.Vector3(shift * normal[0], shift * normal[1], Z_PROBE)
    # A tilted cell's reciprocal vectors have small components along the guide (0.07/um for (1,1) in a 9.9 um cell),
    # so the cell's Bloch condition also admits TE0 and slab modes at k + G. A single point source excited a comb of
    # them 0.007 apart in frequency and split TE0's harminv peak in two (job 15661376 task 2). The source is therefore
    # a row of points along the guide's centreline inside the cell, phased as exp(2 pi i k.r), which excites the
    # wavevector k along the guide only. TE0's main field lies across the guide, along the normal.
    reach = [abs(size / 2 / d) for size, d in ((lx, direction[0]), (ly, direction[1])) if abs(d) > 1e-12]
    half_line = min(reach) if (p != 0 and q != 0) else 0.0
    count = max(1, int(math.ceil(2 * half_line / SOURCE_STEP)))
    offsets = (np.arange(count) + 0.5 - count / 2) * (2 * half_line / count) if half_line else np.zeros(1)
    kvec = np.array([k * direction[0], k * direction[1]])
    sources = []
    for s_along in offsets:
        r = np.array([probe.x, probe.y]) + s_along * direction
        phase = complex(np.exp(2j * np.pi * kvec @ r))
        components = ((mp.Ex, float(normal[0])), (mp.Ey, float(normal[1]))) if pol == "te" else ((mp.Ez, 1.0),)
        for comp_, amp in components:
            if abs(amp) > 1e-12:
                sources.append(mp.Source(mp.GaussianSource(f0, fwidth=DF_REL * f0), component=comp_,
                                         center=mp.Vector3(r[0], r[1], Z_PROBE), amplitude=amp * phase))
    sim = mp.Simulation(cell_size=mp.Vector3(lx, ly, cell_z), resolution=res, geometry=geom,
                        default_material=default_material, sources=sources,
                        boundary_layers=[(mp.PML if boundary == "pml" else mp.Absorber)(thick, direction=mp.Z)],
                        k_point=mp.Vector3(k * direction[0], k * direction[1]), eps_averaging=True,
                        subpixel_tol=SUBPIXEL_TOL, subpixel_maxeval=SUBPIXEL_MAXEVAL, dimensions=3,
                        ensure_periodicity=False)
    component = mp.Ez if pol == "tm" else (mp.Ey if abs(normal[1]) >= abs(normal[0]) else mp.Ex)
    harminv = mp.Harminv(component, probe, f0, DF_REL * f0)
    info = dict(case=case, q=q, p=p, theta_deg=math.degrees(theta), wl=wl, resolution=res, offset_px=offset, pol=pol,
                cell=[lx, ly, cell_z], spacing=spacing, k=k, f0=f0, num_source_points=len(offsets),
                materials="fit" if dispersive else "constant", port_zspan=port_zspan, boundary=boundary,
)
    return sim, harminv, info


def run_case(case, dispersive=False, port_zspan=PORT_ZSPAN, boundary="pml"):
    import meep as mp
    sim, harminv, info = build(case, dispersive, port_zspan, boundary)
    start = time.time()
    sim.init_sim()
    info["t_init"] = time.time() - start
    sim.run(mp.after_sources(harminv), until_after_sources=T_AFTER)
    info["t_run"] = time.time() - start - info["t_init"]
    modes = [tuple(float(np.real(v)) for v in (m.freq, m.Q, abs(m.amp), m.err)) for m in harminv.modes]
    strong = [m for m in modes if abs(m[1]) > 1e3]
    if not strong:
        raise RuntimeError(f"{case}: no high-Q mode among harminv's {modes}")
    # With the phased line source TE0 is excited far more strongly than anything else near f0 (TM0 sits ~1 % higher
    # in frequency at theta = 0); the runner-up's amplitude is kept to show how clean the pick was.
    best = max(strong, key=lambda m: m[2])
    rest = [m for m in modes if m is not best]
    info["runner_up_amp_ratio"] = max((m[2] for m in rest), default=0.0) / best[2]
    info.update(modes=modes, f_fdtd=best[0], n_fdtd=info["k"] / best[0],
                steps=int(round(sim.meep_time() / sim.fields.dt)))
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--build-only", action="store_true", help="set up epsilon and report the cell, no run")
    parser.add_argument("--dispersive", action="store_true", help="the Lorentzian band fits for 1.5-1.6 um")
    parser.add_argument("--port-zspan", type=float, default=PORT_ZSPAN,
                        help="the bend run's port plane height (cell z = it + 2 boundary layers + 0.5 um)")
    parser.add_argument("--boundary", choices=("pml", "absorber"), default="pml",
                        help="z boundary layers as in the bend run: absorber for dispersive runs")
    args = parser.parse_args()
    import meep as mp
    mp.verbosity(1)
    for case in args.cases:
        if args.build_only:
            sim, _, info = build(case, args.dispersive, args.port_zspan, args.boundary)
            start = time.time()
            sim.init_sim()
            info["t_init"] = time.time() - start
            # Rendering check across the guide at mid-height: LN inside, cladding outside.
            n = np.array([-math.sin(math.radians(info["theta_deg"])), math.cos(math.radians(info["theta_deg"]))])
            shift = info["offset_px"] / info["resolution"]
            info["eps_profile"] = [(round(d, 3), float(np.real(sim.get_epsilon_point(
                mp.Vector3(*(n * (d + shift)), 0.15), info["f0"])))) for d in np.arange(-1.0, 1.01, 0.1)]
            result = info
        else:
            result = run_case(case, args.dispersive, args.port_zspan, args.boundary)
        if mp.am_master():
            print("RESULT " + json.dumps(result), flush=True)
            if args.out:
                with open(args.out, "a") as f:
                    f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
