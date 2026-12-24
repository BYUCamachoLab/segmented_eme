"""tfln_bend: the device of the paper, built on segmented_eme. A symmetric racetrack bend in x-cut thin-film lithium
niobate: a clothoid-arc-clothoid path whose 90 degree half is simulated, on a shallow-etched ridge with sloped
sidewalls in a fused-silica cladding.

- materials: LN (Zelmon et al. 1997) and fused silica (Malitson 1965) from their Sellmeier equations; constant
  indices at one wavelength; the Lorentzian band fits used by the dispersive FDTD references.
- geometry: the bend's centreline, its EME cells (equal arc length, mean curvature, midpoint heading), and the LN
  tensor rotated into the guide's frame.
- cells: the ridge cross-section, its materials at a heading, and the solver grid.
- run_bend: one EME run (python -m tfln_bend.run_bend --help).
"""
