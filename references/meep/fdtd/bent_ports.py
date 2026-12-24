"""Mode decomposition onto the modes of a circularly bent waveguide.

meep's get_eigenmode_coefficients solves a port's modes with MPB from the simulation's own
permittivity in the monitor plane, which describes a waveguide that continues straight through the
plane. At a port inside a circular bend the right basis is the bent waveguide's modes, whose
profiles are pushed outward by the bend; the straight modes miss part of the power. On this
repository's TFLN ridge at R = 100 um they miss 0.4 % at 1.55 um and 3.1 % at 0.775 um, as much as the bend loss.

This module solves the bent modes with MPB itself and projects the monitor's DFT fields onto them,
without modifying meep. meep's interpolated DFT arrays misread the fields by a few percent, so the
projection is taken relative to the straight modes of the same MPB setup and carried over to meep's own
straight-mode coefficients, in magnitude and phase, so that a bent port follows meep's phase convention
like a straight one (see bent_mode_coefficients). In the coordinates u = r - R (radial, from the port's centerline at radius R)
and s = R * phi (arc length along the centerline), a waveguide bent at radius R obeys the equations of
a straight waveguide along s with the transformed media (h = 1 + u / R)

    eps'_uu = h eps_uu,  eps'_ss = eps_ss / h,  eps'_zz = h eps_zz,
    eps'_us = eps_us,    eps'_sz = eps_sz,      eps'_uz = h eps_uz,   and the same for mu.

The transformed u and z field components are the physical ones, so the port plane's transverse
fields, all the projection needs, come straight out of MPB. With exact=False the common
approximation eps' = h^2 eps, mu' = mu is used instead.

The materials are taken at the port plane's orientation. For an anisotropic material (x-cut LN) the
crystal axes turn relative to the waveguide around the bend, so the "bent mode" is the local mode of
the bend at that plane.
"""
import time
import warnings
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence

import numpy as np
import meep as mp
from meep import mpb


@dataclass
class BentPortPlane:
    """A port plane inside a circular bend, in meep cell coordinates.

    Attributes:
        center: Centre of the plane, on the waveguide's centerline.
        size: Size of the plane; zero along its normal.
        normal_axis: mp.X or mp.Y, the axis the plane is normal to.
        center_of_curvature: Centre of the bend's circle; only its x and y are used.
    """
    center: mp.Vector3
    size: mp.Vector3
    normal_axis: int
    center_of_curvature: mp.Vector3
    normal: mp.Vector3 = field(init=False)
    transverse: mp.Vector3 = field(init=False)
    radius: float = field(init=False)
    outward_sign: float = field(init=False)

    def __post_init__(self):
        if self.normal_axis not in (mp.X, mp.Y):
            raise ValueError("A bent port plane has to be normal to x or y.")
        # MPB's frame is (normal, transverse, z) and has to be right-handed: normal x transverse = z.
        self.normal = mp.Vector3(1, 0, 0) if self.normal_axis == mp.X else mp.Vector3(0, 1, 0)
        self.transverse = mp.Vector3(0, 0, 1).cross(self.normal)
        radial = mp.Vector3(self.center.x - self.center_of_curvature.x, self.center.y - self.center_of_curvature.y, 0)
        self.radius = radial.norm()
        if self.radius == 0:
            raise ValueError("The centre of curvature is at the port.")
        if abs(radial.dot(self.normal)) > 1e-6 * self.radius:
            raise ValueError(f"The centre of curvature {self.center_of_curvature} is not on the line through the port "
                             f"{self.center} across the waveguide, so the port plane is not radial.")
        self.outward_sign = float(np.sign(radial.dot(self.transverse)))

    @property
    def width(self) -> float:
        return self.size.y if self.normal_axis == mp.X else self.size.x

    @property
    def height(self) -> float:
        return self.size.z

    def lab_point(self, transverse_coord: float, z_coord: float) -> mp.Vector3:
        """Point in meep cell coordinates from coordinates in the plane's MPB frame."""
        return self.center + self.transverse * transverse_coord + mp.Vector3(0, 0, z_coord)

    def frame_rows(self) -> np.ndarray:
        """Rows are the MPB frame's x, y, z axes in lab coordinates."""
        return np.array([[self.normal.x, self.normal.y, 0.0],
                         [self.transverse.x, self.transverse.y, 0.0],
                         [0.0, 0.0, 1.0]])


@dataclass
class BentModes:
    """Bent modes of one port plane, sampled at the monitor's grid points.

    Attributes:
        bands: MPB band numbers, in the order of the arrays' first axis.
        frequencies: Frequencies of the arrays' second axis.
        n_eff: (bands, frequencies) effective index along the centerline, beta / frequency.
        e_t, e_z, h_t, h_z: (bands, frequencies, *grid) transverse fields; t is the plane's
            transverse direction (BentPortPlane.transverse), z is z.
    """
    bands: List[int]
    frequencies: np.ndarray
    n_eff: np.ndarray
    e_t: np.ndarray
    e_z: np.ndarray
    h_t: np.ndarray
    h_z: np.ndarray


def _medium_at(point: mp.Vector3, geometry: Sequence[mp.GeometricObject], default_material: mp.Medium) -> mp.Medium:
    """The medium meep puts at a point: the last object in the list that contains it wins."""
    for obj in reversed(geometry):
        if mp.is_point_in_object(point, obj):
            return obj.material
    return default_material


def _tensor_scale(h: float) -> np.ndarray:
    """Elementwise factors of the conformal map in MPB's (s, u, z) frame."""
    return np.array([[1 / h, 1.0, 1.0],
                     [1.0, h, h],
                     [1.0, h, h]])


def _as_medium(eps: np.ndarray, mu: np.ndarray) -> mp.Medium:
    return mp.Medium(epsilon_diag=mp.Vector3(eps[0, 0], eps[1, 1], eps[2, 2]),
                     epsilon_offdiag=mp.Vector3(eps[0, 1], eps[0, 2], eps[1, 2]),
                     mu_diag=mp.Vector3(mu[0, 0], mu[1, 1], mu[2, 2]),
                     mu_offdiag=mp.Vector3(mu[0, 1], mu[0, 2], mu[1, 2]))


def make_conformal_material(plane: BentPortPlane,
                            geometry: Sequence[mp.GeometricObject],
                            frequency: float,
                            default_material: Optional[mp.Medium] = None,
                            exact: bool = True,
                            conformal: bool = True):
    """MPB material function of the port plane's cross-section, conformally mapped to a straight guide.

    Args:
        plane: The bent port plane.
        geometry: The simulation's geometry, in meep cell coordinates.
        frequency: Frequency at which dispersive media are evaluated.
        default_material: Medium outside every object. Defaults to vacuum.
        exact: Use the exact transformation of eps and mu if True, eps * h^2 if False.
        conformal: Apply the map at all if True; False gives the straight waveguide's cross-section.

    Returns:
        A function of an MPB-frame point returning the transformed mp.Medium.
    """
    default_material = default_material or mp.Medium()
    rows = plane.frame_rows()
    tensors = {}  # id(medium) -> (eps, mu) in the MPB frame

    def tensors_of(medium):
        key = id(medium)
        if key not in tensors:
            if not isinstance(medium, mp.Medium):
                raise TypeError(f"Bent-mode ports support mp.Medium materials only, got {type(medium).__name__}.")
            eps_lab = np.real(np.asarray(medium.epsilon(frequency))).reshape(3, 3)
            mu_lab = np.real(np.asarray(medium.mu(frequency))).reshape(3, 3)
            tensors[key] = (rows @ eps_lab @ rows.T, rows @ mu_lab @ rows.T)
        return tensors[key]

    def material(p):
        eps, mu = tensors_of(_medium_at(plane.lab_point(p.y, p.z), geometry, default_material))
        if not conformal:
            return _as_medium(eps, mu)
        h = 1 + plane.outward_sign * p.y / plane.radius
        if exact:
            scale = _tensor_scale(h)
            return _as_medium(eps * scale, mu * scale)
        return _as_medium(eps * h ** 2, mu)

    return material


def _fix_phase(e_t, e_z, h_t, h_z, w, reference=None):
    """Makes a lossless mode's transverse fields real and fixes their sign.

    The phase makes the unconjugated overlap int (e x h) . n real and positive, which is the
    normalization under which reciprocity reads S12 = S21. That leaves the sign: aligned with a
    reference mode (the same band at the centre frequency) if given, otherwise chosen so the dominant
    transverse E component is positive where it is largest.
    """
    unconjugated = np.sum(w * (e_t * h_z - e_z * h_t))
    phase = np.exp(-0.5j * np.angle(unconjugated))
    e_t, e_z, h_t, h_z = (f * phase for f in (e_t, e_z, h_t, h_z))
    if reference is None:
        dominant = e_t if np.sum(np.abs(e_t) ** 2) >= np.sum(np.abs(e_z) ** 2) else e_z
        sign = np.sign(np.real(dominant.flat[np.argmax(np.abs(dominant))]))
    else:
        sign = np.sign(np.real(np.sum(w * (np.conj(reference[0]) * e_t + np.conj(reference[1]) * e_z))))
    sign = sign or 1.0
    return e_t * sign, e_z * sign, h_t * sign, h_z * sign


def _mpi_comm():
    """MPI.COMM_WORLD if mpi4py is available and meep runs on several processes, else None."""
    if mp.count_processors() == 1:
        return None
    from mpi4py import MPI
    return MPI.COMM_WORLD


def solve_bent_modes(plane: BentPortPlane,
                     geometry: Sequence[mp.GeometricObject],
                     frequencies: Sequence[float],
                     bands: Sequence[int],
                     transverse_coords: np.ndarray,
                     z_coords: np.ndarray,
                     weights: np.ndarray,
                     resolution: float,
                     default_material: Optional[mp.Medium] = None,
                     exact: bool = True,
                     k_guesses: Optional[np.ndarray] = None,
                     tol: float = 1e-8,
                     dispersive: bool = False,
                     conformal: bool = True,
                     verbose: bool = False) -> BentModes:
    """Solves the bent modes of a port plane with MPB and samples them on the monitor's grid.

    MPB treats thee plane as one cell of a periodic lattice, as meep's own mode solver does with the
    monitor plane. The permittivity is set up once (once per frequency if dispersive), and k is found
    per band and frequency by Newton's method on MPB's frequencies and group velocities, which is
    what MPB's find_k does without rebuilding the prmittivity at every step.

    Collective under MPI: every process solves the centre frequency, which fixes the modes' signs,
    then a share of the other frequencies, and the results are summed over the processes.

    Args:
        plane: The bent port plane.
        geometry: The simulation's geometry, in meep cell coordinates.
        frequencies: Frequencies to solve at.
        bands: MPB band numbers to return, 1 being the highest effective index.
        transverse_coords: (Nt,) monitor grid coordinates along the plane's transverse axis,
            relative to the plane's centre and along BentPortPlane.transverse.
        z_coords: (Nz,) monitor grid z coordinates relative to the plane's centre.
        weights: (Nt, Nz) integration weights of the monitor grid, used to fix the phases.
        resolution: MPB resolution in pixels per um.
        default_material: Medium outside every object. Defaults to vacuum.
        exact: Exact transformation of eps and mu if True, eps * h^2 if False.
        k_guesses: Optional (bands, frequencies) starting values for |k|, e.g. meep's straight modes'.
        tol: Relative tolerance on the frequency match.
        dispersive: Rebuild the permittivity at every frequency if True.
        conformal: Solve the bent modes if True, the straight waveguide's modes of the same setup if False.
        verbose: Print progress.

    Returns:
        The modes; see BentModes.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    bands = [int(b) for b in bands]
    num_bands = max(bands)
    lattice = mp.Lattice(size=mp.Vector3(0, plane.width, plane.height))
    kdir = mp.cartesian_to_reciprocal(mp.reciprocal_to_cartesian(mp.Vector3(1), lattice).unit(), lattice)
    grid_t, grid_z = np.meshgrid(transverse_coords, z_coords, indexing="ij")
    points = [mp.Vector3(0, t, z) for t, z in zip(grid_t.ravel(), grid_z.ravel())]

    shape = (len(bands), frequencies.size) + grid_t.shape
    e_t, e_z, h_t, h_z = (np.zeros(shape, dtype=complex) for _ in range(4))
    n_eff = np.zeros((len(bands), frequencies.size))
    comm = _mpi_comm()
    rank, num_ranks = (comm.rank, comm.size) if comm else (0, 1)
    centre = int(np.argmin(np.abs(frequencies - frequencies.mean())))
    mine = [centre] + [i for i in range(frequencies.size) if i % num_ranks == rank and i != centre]

    state = {"ms": None, "n_max": None}
    start = time.time()

    def solver_at(frequency):
        if state["ms"] is None or dispersive:
            material = make_conformal_material(plane, geometry, frequency, default_material, exact, conformal)
            ms = mpb.ModeSolver(geometry_lattice=lattice, default_material=material, resolution=resolution,
                                num_bands=num_bands, force_mu=exact and conformal)
            ms.init_params(mp.NO_PARITY, True)
            # Bound k by the vacuum light line and the largest index in the (transformed) window, with a
            # margin because MPB reports a scalar average of anisotropic permittivities.
            state["ms"], state["n_max"] = ms, 1.1 * np.sqrt(np.real(np.asarray(ms.get_epsilon())).max())
        return state["ms"], state["n_max"]

    def solve(i, row, band, k0, reference):
        frequency = frequencies[i]
        ms, n_max = solver_at(frequency)

        def rootfun(k):
            ms.solve_kpoint(kdir.scale(k))
            velocity = ms.mode_solver.compute_group_velocity_component(kdir)
            return ms.freqs[band - 1] - frequency, velocity[band - 1]

        k = mp.find_root_deriv(rootfun, tol * frequency, frequency * 1.0, frequency * n_max, k0)
        ms.solve_kpoint(kdir.scale(k))
        ms.get_efield(band, bloch_phase=False)
        efield = np.array([[c for c in ms.get_field_point(p)] for p in points])
        ms.get_hfield(band, bloch_phase=False)
        hfield = np.array([[c for c in ms.get_field_point(p)] for p in points])
        # MPB frame components: x along the normal, y along the transverse axis, z.
        fields = [f.reshape(grid_t.shape) for f in (efield[:, 1], efield[:, 2], hfield[:, 1], hfield[:, 2])]
        e_t[row, i], e_z[row, i], h_t[row, i], h_z[row, i] = _fix_phase(*fields, weights, reference)
        n_eff[row, i] = k / frequency
        if verbose:
            print(f"bent mode (rank {rank}): f={frequency:.5f} band {band}: n_eff={n_eff[row, i]:.5f} "
                  f"({time.time() - start:.1f} s)", flush=True)

    for row, band in enumerate(bands):
        for i in mine:
            if k_guesses is not None:
                k0 = float(k_guesses[row, i])
            elif i == centre:
                k0 = frequencies[i] * 0.85 * solver_at(frequencies[i])[1]
            else:
                k0 = n_eff[row, centre] * frequencies[i]
            reference = None if i == centre else (e_t[row, centre], e_z[row, centre])
            solve(i, row, band, k0, reference)

    if comm is not None:
        # Every process solved the centre frequency; keep one copy of it, then sum the shares.
        if rank != 0:
            for f in (e_t, e_z, h_t, h_z):
                f[:, centre] = 0
            n_eff[:, centre] = 0
        e_t, e_z, h_t, h_z, n_eff = (comm.allreduce(f) for f in (e_t, e_z, h_t, h_z, n_eff))

    modes = BentModes(bands, frequencies, n_eff, e_t, e_z, h_t, h_z)
    _warn_edge_modes(modes, plane, grid_t)
    return modes


def _warn_edge_modes(modes: BentModes, plane: BentPortPlane, grid_t: np.ndarray, edge_fraction: float = 0.15):
    """Warns if a mode sits against the outer edge of the window.

    In the conformal frame the index grows outward, so a wide window can host modes trapped at its
    outer edge, which can take the band numbers meant for the guided modes.
    """
    outer = plane.outward_sign * grid_t > (0.5 - edge_fraction) * plane.width
    for row, band in enumerate(modes.bands):
        intensity = np.abs(modes.e_t[row]) ** 2 + np.abs(modes.e_z[row]) ** 2
        share = intensity[:, outer].sum(axis=1) / intensity.reshape(intensity.shape[0], -1).sum(axis=1)
        if share.max() > 0.01 and mp.am_master():
            warnings.warn(f"Bent band {band} at the port centred on {plane.center} keeps up to {share.max():.1%} of its "
                          "energy at the outer edge of the window, so it may not be the guided mode. Check the band "
                          "numbers, or narrow the monitor.")


def monitor_grid(sim: mp.Simulation, monitor, plane: BentPortPlane):
    """The monitor's grid along the plane's transverse axis and z, relative to the plane's centre, and its weights.

    Collective: every MPI process has to call it.
    """
    x, y, z, w = sim.get_array_metadata(dft_cell=monitor)
    lab_transverse = np.asarray(x if plane.normal_axis == mp.Y else y, dtype=float)
    transverse_coords = (lab_transverse - (plane.center.x if plane.normal_axis == mp.Y else plane.center.y)) \
        * (plane.transverse.x if plane.normal_axis == mp.Y else plane.transverse.y)
    z_coords = np.asarray(z, dtype=float) - plane.center.z
    weights = np.squeeze(np.asarray(w))
    return transverse_coords, z_coords, weights.reshape(transverse_coords.size, z_coords.size)


def project_onto_bent_modes(sim: mp.Simulation, monitor, plane: BentPortPlane, modes: BentModes) -> np.ndarray:
    """Coefficients of the monitor's fields in the bent modes, laid out like meep's EigCoeffsResult.alpha.

    Collective: every MPI process has to call it.

    Returns:
        (bands, frequencies, 2) complex array; [..., 0] is the mode travelling along +x or +y (the
        plane's normal axis), [..., 1] along -x or -y. |alpha|^2 is the power in the mode, in
        meep's flux normalization, as for meep's own coefficients.
    """
    transverse_component_e = mp.Ex if plane.normal_axis == mp.Y else mp.Ey
    transverse_component_h = mp.Hx if plane.normal_axis == mp.Y else mp.Hy
    sign = plane.transverse.x if plane.normal_axis == mp.Y else plane.transverse.y
    _, _, weights = monitor_grid(sim, monitor, plane)

    alpha = np.zeros((len(modes.bands), modes.frequencies.size, 2), dtype=complex)
    for i in range(modes.frequencies.size):
        shape = weights.shape
        e_t = sign * np.asarray(sim.get_dft_array(monitor, transverse_component_e, i)).reshape(shape)
        e_z = np.asarray(sim.get_dft_array(monitor, mp.Ez, i)).reshape(shape)
        h_t = sign * np.asarray(sim.get_dft_array(monitor, transverse_component_h, i)).reshape(shape)
        h_z = np.asarray(sim.get_dft_array(monitor, mp.Hz, i)).reshape(shape)
        for row in range(len(modes.bands)):
            me_t, me_z, mh_t, mh_z = (f[row, i] for f in (modes.e_t, modes.e_z, modes.h_t, modes.h_z))
            # (a x b) . n = a_t b_z - a_z b_t, since (t, z, n) is right-handed.
            norm = np.sum(weights * (me_t * np.conj(mh_z) - me_z * np.conj(mh_t)))
            a = np.sum(weights * (e_t * np.conj(mh_z) - e_z * np.conj(mh_t)))
            b = np.sum(weights * (np.conj(me_t) * h_z - np.conj(me_z) * h_t))
            # Forward and backward modes share e_t and have opposite h_t:
            # a = (a+ + a-) N and b = (a+ - a-) conj(N).
            scale = np.sqrt(np.real(norm))
            alpha[row, i, 0] = scale * (a / norm + b / np.conj(norm)) / 2
            alpha[row, i, 1] = scale * (a / norm - b / np.conj(norm)) / 2
    return alpha


def _align_signs(modes: BentModes, reference: BentModes, weights: np.ndarray) -> BentModes:
    """modes, with the sign of each band and frequency flipped where it overlaps negatively with reference's.

    _fix_phase picks the sign of every solve on its own, from the largest value of the dominant component,
    which for a mode with two lobes of nearly the same size can land on either lobe. bent_mode_coefficients
    refers each bent mode to the straight mode of the same band, which it turns into as R -> infinity.
    """
    overlap = np.sum(weights * (np.conj(reference.e_t) * modes.e_t + np.conj(reference.e_z) * modes.e_z),
                     axis=(-2, -1))
    sign = np.where(np.real(overlap) < 0, -1.0, 1.0)[..., None, None]
    if np.all(sign > 0):
        return modes
    return replace(modes, e_t=modes.e_t * sign, e_z=modes.e_z * sign, h_t=modes.h_t * sign, h_z=modes.h_z * sign)


def bent_mode_coefficients(sim: mp.Simulation,
                           monitor,
                           plane: BentPortPlane,
                           frequencies: Sequence[float],
                           bands: Sequence[int],
                           resolution: float,
                           geometry: Sequence[mp.GeometricObject],
                           straight_alpha: np.ndarray,
                           exit_index: int,
                           default_material: Optional[mp.Medium] = None,
                           exact: bool = True,
                           k_guesses: Optional[np.ndarray] = None,
                           dispersive: bool = False,
                           modes: Optional[tuple] = None,
                           verbose: bool = False):
    """Coefficients of a finished simulation's mode monitor in the bent modes of its plane.

    The DFT fields meep hands out (get_dft_array) are interpolated to the voxel centres, which misreads
    them: integrated over the plane they give 15 % less flux than meep's own get_fluxes at 10 pixels/um
    on the TFLN ridge. So the bent modes are not projected on their own. The fields are projected
    onto both the bent modes and the straight modes of the same MPB setup, and the ratio of the two is
    applied to meep's own straight-mode coefficients, which meep computes from the fields at their Yee
    positions. The misreading cancels in the ratio, as does any difference between MPB's and meep's
    discretization of the cross-section, and for R -> infinity the result is meep's own coefficient.

    The coefficients follow meep's phase convention, as a straight port's do. The ratio is complex, so it
    carries them over from the convention of the MPB modes (_fix_phase), which can differ from meep's by a
    sign (it does for planes normal to x in 2D), to meep's. Each bent mode is first referred to the straight
    mode of the same band, its sign chosen so that the two overlap positively, so a bent mode has the sign
    meep gives the straight mode it turns into as R -> infinity.

    Collective: every MPI process has to call it. Pass modes from an earlier call to skip the mode solves.

    Args:
        sim, monitor: The finished simulation and its mode monitor in the plane.
        plane: The bent port plane.
        frequencies: The monitor's frequencies.
        bands: MPB band numbers, the same for the bent and the straight modes.
        resolution: MPB resolution in pixels per um, normally the simulation's.
        geometry: The simulation's geometry, in meep cell coordinates.
        straight_alpha: (bands, frequencies, 2) meep's straight-mode coefficients at the monitor, with the modes
            solved for the wave leaving the device (componentsim.port_mode_coefficients); meep's default solve
            along +x or +y reads a wave leaving towards -x or -y low.
        exit_index: Index of the last axis of alpha for the wave leaving the device through this port;
            the ratio is taken in that direction and applied to both.
        default_material, exact, k_guesses, dispersive, verbose: As for solve_bent_modes.
        modes: (bent, straight) BentModes from an earlier call.

    Returns:
        (alpha, modes, diagnostics): alpha laid out like meep's EigCoeffsResult.alpha, the (bent, straight)
        modes for reuse, and a dict with 'bent_over_straight', the power in each bent mode over that in the
        straight mode of the same band, and 'calibration', meep's straight-mode power over the projected one.
    """
    transverse_coords, z_coords, weights = monitor_grid(sim, monitor, plane)
    if modes is None:
        modes = tuple(solve_bent_modes(plane, geometry, frequencies, bands, transverse_coords, z_coords, weights,
                                       resolution, default_material=default_material, exact=exact,
                                       k_guesses=k_guesses, dispersive=dispersive, conformal=conformal,
                                       verbose=verbose)
                      for conformal in (True, False))
    bent, straight = modes
    bent = _align_signs(bent, straight, weights)
    a_bent = project_onto_bent_modes(sim, monitor, plane, bent)
    a_straight = project_onto_bent_modes(sim, monitor, plane, straight)
    # meep's coefficient over the projected one, for the same straight mode in the exit direction. Its
    # magnitude undoes the misreading of the interpolated DFT fields, its phase the difference between the
    # MPB modes' phase convention and meep's.
    calibration = straight_alpha[..., exit_index] / a_straight[..., exit_index]
    alpha = a_bent * calibration[..., None]
    diagnostics = {"bent_over_straight": np.abs(a_bent[..., exit_index]) ** 2 / np.abs(a_straight[..., exit_index]) ** 2,
                   "calibration": np.abs(calibration) ** 2}
    return alpha, (bent, straight), diagnostics
