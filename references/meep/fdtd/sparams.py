"""S-parameters of a gdsfactory component with Meep: eigenmode sources and mode decomposition at the ports (straight
or bent). Vendored from the authors' lab code for the FDTD references of this repository."""
from typing import Union, Optional, Iterable, Tuple, List, Dict, Self, Any
from enum import Enum
import warnings
import numpy as np
import meep as mp
import gdsfactory as gf
from gdsfactory.technology import LayerStack
from gdsfactory.typings import ComponentSpec
from gdsfactory.pdk import get_layer_stack
from kfactory.ports import DPorts
import matplotlib.pyplot as plt

from .geometry import (
    get_meep_background_material,
    get_meep_geometry_from_component,
    layer_tuple_of_level,
    MaterialDict,
)
from .bent_ports import BentPortPlane, bent_mode_coefficients

class PortFacingDir(Enum):
    """ Enum class for denoting which cartesian xy-direction an optical port is facing.
        Contains convenience functions to convert between gdsfactory orientation and meep kpoints, etc.
    """
    RIGHT = 0
    UP = 1
    LEFT = 2
    DOWN = 3
    
    def is_horizontal(self):
        return self.value % 2 == 0
    
    def to_angle(self):
        """ Converts the enum value to a gdsfactory orientation angle.

        Returns:
            float: Angle of the port in degrees from positive x axis counterclockwise.
        """
        return self.value * 90
    
    def to_meep_kpoint(self) -> mp.Vector3:
        """ Converts a port direction to a unit meep kpoint Vector3 in the same direction the port is facing.

        Returns:
            mp.Vector3: Meep kpoint unit Vector3 in the direction the port is facing.
        """
        meep_direction_dict = {PortFacingDir.RIGHT.name : mp.Vector3(1,0,0),
                               PortFacingDir.LEFT.name : mp.Vector3(-1,0,0),
                               PortFacingDir.UP.name : mp.Vector3(0,1,0),
                               PortFacingDir.DOWN.name : mp.Vector3(0,-1,0)}
        
        return meep_direction_dict[self.name]
    
    def get_source_displacement_vector(self, displacement: float) -> mp.Vector3:
        """ Provide a vector that can be added to the input port's location to determine where to put the meep source
            for a simulation. 

        Args:
            displacement (float): Distance between input port and source in meep units.

        Returns:
            mp.Vector3: Displacement vector between the meep input port monitor and the source.
        """
        return self.to_meep_kpoint() * displacement
    
    def forward_direction_index(self) -> int:
        """ Get the directionality index of the mode exiting the simulation at a mode monitor.
            This index is normally used for the sparameter monitors.

        Returns:
            int: Direction index to use with get_eigenmode_coefficients(...) matching the simulation-exiting mode.
        """
        return int(self.value / 2)
    
    def backward_direction_index(self) -> int:
        """ Get the directionality index of the mode entering the simulation at a mode monitor.
            This index is normally used for the input monitor.

        Returns:
            int: Direction index to use with get_eigenmode_coefficients(...) matching the simulation-entering mode.
        """
        return int(1 - int(self.value / 2))
    
    @staticmethod
    def get_port_facing_direction(angle: float) -> Self:
        """ Factory method to generate a PortFacingDirection object from a gdsfactory port orientation.

        Args:
            angle (float): The gdsfactory port's orientation angle.

        Raises:
            ValueError: If the angle is not a valid value (0 <= angle < 360 are valid).

        Returns:
            PortFacingDirection: The PortFacingDirection object matching the port's direction.
        """
        if ((angle >= 0 and angle <= 45) or (angle > 315 and angle < 360)):
            return PortFacingDir.RIGHT
        elif (angle > 45 and angle <= 135):
            return PortFacingDir.UP
        elif (angle > 135 and angle <= 225):
            return PortFacingDir.LEFT
        elif (angle > 225 and angle <= 315):
            return PortFacingDir.DOWN
        else:
            raise ValueError(f"Invalid port orientation value: {angle}")

def validate_symmetry_dict(symmetry_dict: Dict[Tuple[str, str], Iterable[Tuple[str, str]]], comp_ports: DPorts) -> None:
    """ Validate the symmetry dictionary, making sure none of the following cases happen:
            1. A port name (either as a key or a value) is not a port name in the component's port dict.
            2. A port pair occurs twice in the value iterables. The 2nd and further occurrances are likely mistakes and
               if allowed, the last simulated occurrance would overwrite the previous ones, leading to potentially undesirable
               output.
            3. A port pair is both a key and a value in the symmetry dict. Again, could lead to undesirable output based on
               the ordering of when a port pair is a key and a value.

    Args:
        symmetry_dict (Dict[Tuple[str, str], Iterable[Tuple[str, str]]]):
            Symmetry dictionary where the keys are the port name pairs matching the s-parameters that need to be simulated,
            and the values are iterables containing the port pairs for which the matching s-parameters are to be copied to.
        comp_ports (DPorts): The kfactory port dictionary from port names to Port objects.

    Raises:
        ValueError: If any of the cases in the function description are true.
    """
    comp_port_keys = comp_ports.get_all_named().keys()
    
    key_port_pair_set = set()
    val_port_pair_set = set()
    for key, values in symmetry_dict.items():
        # Check whether each sparameter port pair
        for keyidx in key:
            # Has valid port names
            if keyidx not in comp_port_keys:
                raise ValueError(f"Port name {keyidx} from port combination {key} in symmetry dict not a port of provided component. Port names: {comp_port_keys}")
        key_port_pair_set.add(key)
        # Check whether each target port pair
        for val_port_pair in values:
            # Has valid port names
            for validx in val_port_pair:
                if validx not in comp_port_keys:
                    raise ValueError(f"Port name {validx} from port combination {val_port_pair} in symmetry dict not a port of provided component. Port names: {comp_port_keys}")
            # Is a duplicate of another port pair in the list - sparameter is assigned values twice.
            if val_port_pair in val_port_pair_set:
                raise ValueError(f"Port pair {val_port_pair} occurs more than once in the symmetry dictionary.")
            # Is also present as a "source" sparameter port pair
            if val_port_pair in key_port_pair_set:
                raise ValueError(f"Port pair {val_port_pair} is both a target and source port pair in the symmetry dictionary.")
            val_port_pair_set.add(val_port_pair)
            
def resolve_port_bands(bands: Union[int, List[int], Dict[str, Union[int, List[int]]]],
                       comp_ports: DPorts) -> Dict[str, List[int]]:
    """ Expand sim_component's bands argument into the list of MPB band numbers used at each port.

    Args:
        bands (Union[int, List[int], Dict[str, Union[int, List[int]]]]): A band number or a list of them,
            used at every port, or a dict from port name to the band number(s) used at that port.
        comp_ports (DPorts): The kfactory port dictionary from port names to Port objects.

    Raises:
        ValueError: If a dict of bands does not name every port exactly, or a port has no bands.

    Returns:
        Dict[str, List[int]]: The band numbers of every port, keyed by port name.
    """
    port_names = list(comp_ports.get_all_named().keys())

    def as_list(port_bands):
        return [int(port_bands)] if isinstance(port_bands, (int, np.integer)) else [int(b) for b in port_bands]

    if not isinstance(bands, dict):
        return {name: as_list(bands) for name in port_names}

    missing = sorted(set(port_names) - set(bands))
    unknown = sorted(set(bands) - set(port_names))
    if missing or unknown:
        raise ValueError(f"A bands dict must give the bands of every port and no others. Missing ports: {missing}, "
                         f"unknown ports: {unknown}. Port names: {port_names}.")
    port_bands = {name: as_list(bands[name]) for name in port_names}
    empty = [name for name, band_list in port_bands.items() if not band_list]
    if empty:
        raise ValueError(f"Ports {empty} have no bands.")
    return port_bands

def get_distance_to_edge(port: gf.Port, cell_size: mp.Vector3, margin_displacement_vector: mp.Vector3) -> float:
    """ Gets the distance from a port to the edge of the simulation the port is facing towards.

    Args:
        port (gf.Port): gdsfactory Port object whose distance to the edge we're calculating.
        cell_size (mp.Vector3): Meep simulation cell size.
        margin_displacement_vector (mp.Vector3): Displacement vector of the geometry due to unbalanced margins.

    Raises:
        ValueError: If the port location is outside the simulation cell.

    Returns:
        float: Distance from the port to the edge of the simulation.
    """
    port_facing_dir = PortFacingDir.get_port_facing_direction(port.orientation)
    port_center = mp.Vector3(x=port.center[0], y=port.center[1]) + margin_displacement_vector
    
    if np.abs(port_center.x) > cell_size[0] / 2 or np.abs(port_center.y) > cell_size[1] / 2:
        raise ValueError(f"Port location outside simulation cell. Port location:{port.center}, cell size: {cell_size}.")
    
    # Based on which way the port is facing, find the distance to the simulation edge.
    if port_facing_dir is PortFacingDir.RIGHT:
        return cell_size[0] / 2 - port_center.x
    elif port_facing_dir is PortFacingDir.LEFT:
        return cell_size[0] / 2 + port_center.x
    elif port_facing_dir is PortFacingDir.UP:
        return cell_size[1] / 2 - port_center.y
    else:
        return cell_size[1] / 2 + port_center.y

def get_port_plane_size(port_width: float,
                        port_zspan: float,
                        is_horizontal: bool,
                        monitor_size: Optional[float] = None) -> mp.Vector3:
    """ Size of the meep source/monitor plane belonging to one port.

        The plane is flat along the port's own axis and spans monitor_size across it.

    Args:
        port_width (float): Width of the gdsfactory port in um.
        port_zspan (float): Vertical extent of the plane in um, 0 in 2D.
        is_horizontal (bool): True if the port faces along x.
        monitor_size (float, optional): Transverse size of the plane in um.
            Defaults to None, in which case three times the port width is used.

    Returns:
        mp.Vector3: The meep size vector for the port's source and monitor planes.
    """
    transverse_size = 3 * port_width if monitor_size is None else monitor_size
    if is_horizontal:
        return mp.Vector3(0, transverse_size, port_zspan)
    return mp.Vector3(transverse_size, 0, port_zspan)

def port_mode_coefficients(simulation: mp.Simulation,
                           monitor: mp.simulation.DftFlux,
                           bands: List[int],
                           travel_direction: mp.Vector3) -> mp.simulation.EigCoeffsResult:
    """ meep's get_eigenmode_coefficients, with the modes solved for waves travelling along travel_direction.

        meep evaluates each mode at the monitor's DFT samples, which lie up to half a pixel off the
        plane along its normal, including the mode's own phase exp(i k.r). That phase is right for a
        wave travelling along the solve's k and wrong by exp(2i k.dr) for one travelling against it,
        so the counter-propagating wave's |alpha|^2 comes out low by about cos^2(k dx): 0.51 at 10
        px/um, 0.86 at 20 and about 0.94 at 30 for telecom TE0 in LN (the coefficient in the solve's
        own direction is exact; see simulations/racetrack_bend_and_pulley/meep_checks/
        backward_port_check.py). meep's default solve is along +x or +y, which read every wave
        travelling along -x or -y low. Solve along the wave that is to be read.

        The alpha array keeps meep's layout: index 0 of the last axis is the wave travelling along
        +x or +y, index 1 the wave along -x or -y, whatever travel_direction is.

        Phase convention: meep fixes each solved mode's phase deterministically, so a wave is always
        referred to the mode solved for its own direction of travel. Where two components are joined
        in a circuit, the wave leaving one and entering the other then refer to the same mode. The
        incoming and outgoing modes of one port may differ by a sign from meep's convention; that is
        the same at every port with the same cross-section and drops out of S_ij = S_ji.

    Args:
        simulation (mp.Simulation): The simulation the monitor belongs to, after it has run.
        monitor (mp.simulation.DftFlux): The mode monitor, a single plane normal to x or y.
        bands (List[int]): Bands to decompose into.
        travel_direction (mp.Vector3): Unit vector of the wave whose coefficients have to be exact.

    Returns:
        mp.simulation.EigCoeffsResult: As returned by get_eigenmode_coefficients.
    """
    # The same starting wavenumber meep picks by default, f sqrt(eps) at the plane's centre, but
    # along travel_direction. MPB then solves for the band's k at each frequency from there.
    n_guess = float(np.sqrt(np.abs(simulation.get_epsilon_point(monitor.regions[0].center))))
    return simulation.get_eigenmode_coefficients(monitor, bands,
                                                 kpoint_func=lambda freq, band: travel_direction * (freq * n_guess))

def validate_port_planes(comp_ports: DPorts,
                         cell_size: List[float],
                         margin_displacement_vector: mp.Vector3,
                         port_zspan: float,
                         source_monitor_distance: float,
                         monitor_size: Optional[float] = None) -> None:
    """ Check that every port's source and monitor plane fits inside the simulation cell.

        Meep raises errors from deep inside its C++ core when a source is wider than the cell, so
        the planes are checked up front instead. Making them fit is the caller's job: widen the
        margins or the active component size, or pass a smaller monitor_size.

    Args:
        comp_ports (DPorts): The kfactory port dictionary from port names to Port objects.
        cell_size (List[float]): Meep simulation cell size.
        margin_displacement_vector (mp.Vector3): Displacement vector of the geometry due to unbalanced margins.
        port_zspan (float): Vertical extent of the port planes in um, 0 in 2D.
        source_monitor_distance (float): Distance between the meep source and the input port monitor.
        monitor_size (float, optional): Transverse size of the port planes in um.
            Defaults to None, in which case three times each port's width is used.

    Raises:
        ValueError: If any port's source or monitor plane reaches outside the simulation cell.
    """
    tolerance = 1e-9
    for port_name, port in comp_ports.get_all_named().items():
        port_direction = PortFacingDir.get_port_facing_direction(port.orientation)
        plane_size = get_port_plane_size(port.width, port_zspan, port_direction.is_horizontal(), monitor_size)

        # A monitor narrower than the waveguide clips the mode it is supposed to measure.
        if monitor_size is not None and port.width > monitor_size:
            warnings.warn(f"Port {port_name!r} is {port.width} um wide but monitor_size is {monitor_size} um, "
                          "so the monitor is narrower than the waveguide and will clip the mode.")

        monitor_center = mp.Vector3(port.center[0], port.center[1], 0) + margin_displacement_vector
        source_center = monitor_center + port_direction.get_source_displacement_vector(source_monitor_distance)

        for plane_name, plane_center in (("monitor", monitor_center), ("source", source_center)):
            for axis, axis_name in enumerate("xyz"):
                if cell_size[axis] == 0:
                    continue
                lowest = plane_center[axis] - plane_size[axis] / 2
                highest = plane_center[axis] + plane_size[axis] / 2
                if lowest < -cell_size[axis] / 2 - tolerance or highest > cell_size[axis] / 2 + tolerance:
                    raise ValueError(
                        f"The {plane_name} plane of port {port_name!r} spans {axis_name} from {lowest:.4f} to "
                        f"{highest:.4f} um, which reaches outside the simulation cell's "
                        f"{axis_name} range of {-cell_size[axis]/2:.4f} to {cell_size[axis]/2:.4f} um. "
                        "Increase the margins or active_comp_size, or pass a smaller monitor_size."
                    )

def add_waveguides_to_ports(comp: gf.Component,
                            cell_size: mp.Vector3,
                            margin_displacement_vector: mp.Vector3,
                            sidewall_width: float,
                            wg_layer: Tuple[int, int]) -> gf.Component:
    """ Add waveguides (gf.component.straight) to each port in the simulation to stretch the ports to the edge of the simulation
        to avoid reflection errors caused by the ports stopping before the edge of the simulation region.

    Args:
        comp (gf.Component): gdsfactory Component that is being simulated.
        cell_size (mp.Vector3): Meep simulation cell size.
        margin_displacement_vector (mp.Vector3): Displacement vector of the geometry due to unbalanced margins.
        wg_layer (Tuple[int, int]): The layout layer to put the waveguides on for the component.

    Returns:
        gf.Component: The provided component with waveguides added to the ports,
                      but the port locations are in the same location as before for simulation purposes.
    """
    comp_with_waveguides = gf.Component()
    original_comp = comp_with_waveguides.add_ref(comp)
    # For each port in the component
    for port in original_comp.ports:
        # Calculate its distance to the edge of the simulation
        dist_to_sim_edge = get_distance_to_edge(port, cell_size, margin_displacement_vector)
        # and add a straight waveguide that goes past the simulation edge.
        port_extension = gf.components.straight(length=dist_to_sim_edge + 2, cross_section=gf.cross_section.cross_section(width=port.width, layer=wg_layer))
        extension_wg = comp_with_waveguides.add_ref(port_extension)
        extension_wg.connect('o1', port)
        port_dir = PortFacingDir.get_port_facing_direction(port.orientation)
        sidewall_adjustment_vector = (-2*sidewall_width * port_dir.to_meep_kpoint().x, -2*sidewall_width * port_dir.to_meep_kpoint().y)
        extension_wg.move(origin=(0, 0), destination=sidewall_adjustment_vector)
    
    comp_with_waveguides.add_ports(original_comp.ports)
    return comp_with_waveguides

def make_bent_port_planes(bent_ports: Dict[str, Tuple[float, float]],
                           comp_ports: DPorts,
                           input_ports: Dict[str, gf.Port],
                           margin_displacement_vector: mp.Vector3,
                           port_zspan: float,
                           monitor_size: Optional[float]) -> Dict[str, BentPortPlane]:
    """ Monitor planes of the ports that sit inside circular bends, in meep cell coordinates.

    Args:
        bent_ports (Dict[str, Tuple[float, float]]): Port name to the (x, y) centre of its bend, in component coordinates.
        comp_ports (DPorts): The kfactory port dictionary from port names to Port objects.
        input_ports (Dict[str, gf.Port]): The ports that will be excited.
        margin_displacement_vector (mp.Vector3): Displacement vector of the geometry due to unbalanced margins.
        port_zspan (float): Vertical extent of the port planes in um, 0 in 2D.
        monitor_size (float, optional): Transverse size of the port planes in um, None for three port widths.

    Raises:
        ValueError: If a bent port is not a port of the component, is an input, or its centre is not radial to it.

    Returns:
        Dict[str, BentPortPlane]: The bent port planes, keyed by port name.
    """
    port_names = comp_ports.get_all_named().keys()
    unknown = sorted(set(bent_ports) - set(port_names))
    if unknown:
        raise ValueError(f"bent_ports {unknown} are not ports of the component. Port names: {list(port_names)}.")
    excited = sorted(set(bent_ports) & set(input_ports))
    if excited:
        raise ValueError(f"Bent ports {excited} would be excited, but meep cannot launch a bent mode. Leave them out of "
                         "symmetry_dict's keys and fill in their column by reciprocity.")

    planes = {}
    for name, center in bent_ports.items():
        port = comp_ports[name]
        direction = PortFacingDir.get_port_facing_direction(port.orientation)
        planes[name] = BentPortPlane(
            center=mp.Vector3(port.center[0], port.center[1], 0) + margin_displacement_vector,
            size=get_port_plane_size(port.width, port_zspan, direction.is_horizontal(), monitor_size),
            normal_axis=mp.X if direction.is_horizontal() else mp.Y,
            center_of_curvature=mp.Vector3(center[0], center[1], 0) + margin_displacement_vector)
    return planes

BOUNDARY_THICKNESS_WAVELENGTHS = {"pml": 0.75, "absorber": 1.5}

# Height above and below the layer stack that sim_component's port planes (eigenmode sources and mode monitors) span
# in 3D, in um. MPB solves the port mode on the plane as one period of a periodic structure, so a plane that cuts off
# the guided mode's evanescent tail in the cladding raises its n_eff. For a TFLN ridge the bias falls as
# exp(-5.2/um x plane height), the mode's decay rate in the oxide, the same at 40 and 50 px/um: +3.8e-4 with the
# earlier 3 x 0.6 um planes, +1.7e-5 with 0.9 um margins (2.4 um planes). Before 2026-11-19 the planes were
# 3 x layer_stack_thickness tall (simulations/directional_coupler/meep_checks/mpb_plane_check.py, jobs 15538345-6).
# The cell grows with the planes, which stay 0.25 um clear of the PML: planes whose edges came within ~0.05 um of the
# PML read 2-5e-4 low for reasons not pinned down.
PORT_Z_MARGIN = 0.9


def default_port_zspan(layer_stack_thickness: float) -> float:
    """sim_component's default port plane height in 3D, in um: the layer stack plus PORT_Z_MARGIN above and below."""
    return layer_stack_thickness + 2 * PORT_Z_MARGIN


def boundary_layer_thickness(boundary_type: str, wavelength: float) -> float:
    """Thickness of sim_component's boundary layers of the given type ("pml" or "absorber") at a centre wavelength."""
    if boundary_type not in BOUNDARY_THICKNESS_WAVELENGTHS:
        raise ValueError(f"boundary_type must be one of {sorted(BOUNDARY_THICKNESS_WAVELENGTHS)}, not {boundary_type!r}")
    return BOUNDARY_THICKNESS_WAVELENGTHS[boundary_type] * wavelength


def boundary_layers(boundary_type: str, thickness: float) -> list:
    """The meep boundary_layers list: PML or Absorber of the given thickness."""
    boundary_layer_thickness(boundary_type, 1.0)  # validates the type
    return [mp.PML(thickness) if boundary_type == "pml" else mp.Absorber(thickness)]


def sim_component(comp: ComponentSpec,
                  active_comp_size: Tuple[float, float],
                  optical_port_layer: Tuple[int, int],
                  xmargin_left: float = 0,
                  xmargin_right: float = 0,
                  ymargin_bot: float = 0,
                  ymargin_top: float = 0,
                  zmargin_bot: float = 0,
                  zmargin_top: float = 0,
                  layer_stack: Optional[LayerStack] = None,
                  unpatterned_layers: Optional[List[str]] = None,
                  background_layer: Optional[str] = None,
                  materials: Optional[Union[MaterialDict, float]] = None,
                  layer_stack_thickness: float = 0.22,
                  port_zspan: Optional[float] = None,
                  sim_is_3d: bool = False,
                  freq_points: Optional[np.ndarray] = None,
                  use_subpixel_smoothing: bool = True,
                  subpixel_tol: float = 1e-4,
                  subpixel_maxeval: int = 100000,
                  max_edge_len: float = 1.0,
                  tilted_as_mesh: bool = True,
                  is_dispersive: bool = True,
                  boundary_type: str = "pml",
                  bands: Union[List[int], int, Dict[str, Union[List[int], int]]] = 1,
                  resolution=50,
                  source_monitor_distance=0.5,
                  monitor_size: Optional[float] = None,
                  symmetry_dict : Optional[Dict] = None,
                  bent_ports: Optional[Dict[str, Tuple[float, float]]] = None,
                  decay_threshold: float = 1e-4,
                  reflection_subtraction: bool = True,
                  plot: bool = False,
                  plot_cross_section_points: mp.Vector3 = mp.Vector3(),
                  run: bool = True,
                  fluxes: Optional[Dict[Tuple[Tuple[str, str], int], np.ndarray]] = None
                  ) -> Dict[Tuple[Tuple[str, str], int], np.ndarray]:
    r""" Calculate the scattering parameters of a gdsfactory Component using meep.
    
        .. code::

            symmetry_dict = {
                ("o1","o1)": [("o2","o2"), ("o3","o3"), ("o4","o4")],
                ("o1","o2"): [("o2","o1"), ("o3","o4"), ("o4","o3")],
                ("o1","o3"): [("o3","o1"), ("o2","o4"), ("o4","o2")],
                ("o1","o4"): [("o4","o1"), ("o2","o3"), ("o3","o2")],
            }

        - Only simulations using the first key port names (0th index) as input will be run
        - The associated value is another dict whose keys are the port pairs
          whose S-parameters are computed when this source is active
        - The values of these inner dicts are lists of pairs of port names
          whose s-parameters values are set to the values of the key port pair's sparameters
        
        .. code::

            XY-view
                ________________________________
                |                               |
                | xmargin_left                  | port_extension
                |<--------->                    |<-->
             o2_|___________          _________||_o3
                |           \        /          |
                |            \      /           |
                |             ======            |
                |            /      \           |
             o1_|___________/        \__________|_o4
                |   |                 <-------->|
                |   |ymargin_bot   xmargin_right|
                |   |                           |
                |___|___________________________|

            YZ-view
                ________________________________
                |                     |         |
                |                     |         |
                |                   zmargin_top |
                | ymargin_bot         |         |
                |<---> _____         _|___      |
                |     |     |       |     |     |
                |     |     |       |     |     |
                |     |_____|       |_____|     |
                |       |                  <--->|
                |       |          ymargin_top  |
                |       |                       |
                |       |zmargin_bot            |
                |_______|_______________________|

    Args:
        comp (ComponentSpec): gdsfactory component to simulate
        active_comp_size (Tuple[float, float]): The size of the component section to simulate. This is used to get around the component size being
                                            larger than desired if background materials are defined in the components.
        optical_port_layer (Tuple[int, int]): The layout layer the optical ports of the component are on.
        xmargin_left (float, optional): Margin on the left x-axis side of the simulation in meep units. Defaults to 0.
        xmargin_right (float, optional): Margin on the right x-axis side of the simulation in meep units. Defaults to 0.
        ymargin_bot (float, optional): Margin on the bottom y-axis side of the simulation in meep units. Defaults to 0.
        ymargin_top (float, optional): Margin on the top y-axis side of the simulation in meep units. Defaults to 0.
        zmargin_bot (float, optional): Margin on the bottom z-axis side of the simulation in meep units. Defaults to 0.
        zmargin_top (float, optional): Margin on the top z-axis side of the simulation in meep units. Defaults to 0.
        layer_stack (LayerStack, optional): gdsfactory LayerStack describing the platform's layers.
            Defaults to None in which case the default gdsfactory PDK's layer stack is used.
        unpatterned_layers (List[str], optional): Names of layer stack levels to simulate as slabs spanning the whole
            cell, e.g. the cladding, box and film. Defaults to None.
        background_layer (str, optional): Name of one of unpatterned_layers, typically the cladding, to make meep's
            default material instead of a slab. The cell is the same, but meep's epsilon setup no longer has to test
            that slab at every point it samples. See fdtd.geometry.get_meep_geometry_from_component for the
            conditions. Defaults to None.
        materials (Union[MaterialDict, float], optional): Meep material functions to use for the platform's geometry.
            Defaults to None in which case all materials have an index of 1.
        layer_stack_thickness (float, optional): The total thickness of the active components' layers. Defaults to 0.22.
        port_zspan (float, optional): Height of the port planes (sources and mode monitors) in 3D, in um, centred on the
            cell's z centre. The cell's z span is this plus 0.5 um, the z margins and both boundary layers. Defaults to
            None: default_port_zspan(layer_stack_thickness), the stack plus PORT_Z_MARGIN = 0.9 um above and below
            (2.4 um for the TFLN stack of this repository). Ignored in 2D.
        sim_is_3d (bool, optional): Set to True for 3D simulations. Defaults to False, in which case the simulation is 2D.
        freq_points (np.array, optional): The frequency points at which the simulation records data.
            Defaults to None, in which case there is only one wavelength point at 1.55 in meep units.
        subpixel_tol (float, optional): Tolerance of meep's adaptive integration for subpixel smoothing. Defaults to meep's 1e-4.
        subpixel_maxeval (int, optional): Most integrand evaluations per voxel for subpixel smoothing. Defaults to meep's 100000.
            Voxels cut by tilted sidewalls tend to use them all, which can make the epsilon setup take hours on
            large cells; a larger tolerance and fewer evaluations cut that at little cost in accuracy.
        max_edge_len (float, optional): Longest prism edge in um. Longer edges are split to work around libctl
            rendering long edges bulged outward (see fdtd.geometry._subdivide_long_edges). Every extra vertex
            slows down the epsilon setup, so use the largest value whose bulge is well below a pixel. Applies to
            prisms only: 2D geometry, untilted layers, and tilted ones with tilted_as_mesh=False. Defaults to 1.0.
        tilted_as_mesh (bool, optional): In 3D, build layers with tilted sidewalls as triangle meshes instead of meep
            prisms, which is faster and avoids libctl 4.7.1 smoothing long curved tilted prisms wrongly; see
            fdtd.geometry.get_meep_geometry_from_component. Defaults to True.
        is_dispersive (bool, optional): Set to True if the simulation uses dispersive materials, which turns off subpixel smoothing
            and reflection normalization since those methods don't work with dispersive materials in meep at the time of making this function. Defaults to True.
        boundary_type (str, optional): The cell's boundary layers: "pml" (0.75 of the centre wavelength thick) or
            "absorber" (meep's Absorber, 1.5 of the centre wavelength, since it absorbs more gradually). Until 2026-11-16
            every dispersive run used the Absorber, from a remembered but unreproduced instability of PML with
            dispersive media; PML needs about half the cell's boundary volume. If a dispersive run with PML diverges
            (meep aborts on NaN/Inf fields), rerun it with "absorber". Defaults to "pml".
        bands (Union[List[int], int, Dict[str, Union[List[int], int]]], optional): The MPB band numbers of the modes to use.
            An int or a list applies to every port. A dict gives each port its own band numbers, keyed by port name, and
            must name every port; use it when the same mode has a different band number at different ports, e.g. TE0 in
            anisotropic LN whose ordering against the TM modes depends on the propagation direction. Every input port is
            excited in each of its bands, and every monitor is decomposed into the bands of its own port. Defaults to 1.
        resolution (int, optional): The meep simulation resolution (# of pixels/meep unit). Defaults to 50.
        source_monitor_distance (float, optional): The distance between the meep source and the input port monitor. Defaults to 0.5.
        monitor_size (float, optional): The transverse size of every source and monitor plane in meep units.
            Defaults to None, in which case each plane is three times its own port's width. The planes must fit
            inside the simulation cell, which is checked before the simulation is built.
        symmetry_dict (Dict, optional): The symmetry dictionary which describes how to assign values to the s-parameter matrix.
            Defaults to None in which case no symmetries are used.
        bent_ports (Dict[str, Tuple[float, float]], optional): Ports that sit inside a circular bend, keyed by port name, each
            with the (x, y) centre of its bend's circle in the component's coordinates. Their monitors are decomposed into
            the modes of the bent waveguide instead of meep's straight-waveguide modes (see fdtd.bent_ports); the band
            numbers in bands then count the bent modes. Each bent mode takes the phase convention of meep's straight mode
            of the same band, which it turns into as R -> infinity. The centre has to lie on the line through the port across the
            waveguide. meep cannot launch bent modes, so bent ports cannot be inputs: leave them out of symmetry_dict's
            keys and fill in their column by reciprocity. Defaults to None, i.e. no bent ports.
        decay_threshold (float, optional): The cumulative FT change decay threshold to use for stopping the meep simulations. Defaults to 1e-4.
        reflection_subtraction (bool, optional): Set to True to simulate the field profile of the various input ports and load the negated
            field values into the input port's monitor for a more accurate reflection calculation. Defaults to True, but needs to be set to False for a dispersive simulation.
        plot (bool, optional): Plots the simulation region before running the simulation if True. Defaults to False.
        plot_cross_section_points (mp.Vector3): The points at which the cross-section planes should cross the corresponding axis when plotting. Defaults to mp.Vector3().
        run (bool, optional): Does not run the simulation or calculate the sparameters if False. Defaults to True.
        fluxes (Dict, optional): A dict to fill with the net power flux through every port plane along +x or +y
            (mp.get_fluxes of the mode monitors), divided by the power of the incident mode, under the keys of the
            S-parameters. It includes the power that the port's bands leave out. With reflection subtraction the input
            port's entry is that of the reflected wave alone. Defaults to None.

    Returns:
        Dict[Tuple[Tuple[str,str], int], np.ndarray]: S-parameter dictionary. Keys are a tuple of strings ('input port name', 'output port name')
            and the band number the input port was excited in. Values have shape (number of bands of the output port, number of frequencies):
            the output port's eigenmode coefficient in each of its bands, normalized by the input port's coefficient in the excited band.
    """

    # Check symmetry dict inputs and other inputs to the function
    if symmetry_dict is not None:
        validate_symmetry_dict(symmetry_dict, comp.ports)
    layer_stack = layer_stack or get_layer_stack()
    port_bands = resolve_port_bands(bands, comp.ports)
    if freq_points is None:
        wl_points = np.array([1.55])
        freq_points = 1 / wl_points
    
    # Frequency points for the simulation
    fcen = (freq_points[0] + freq_points[-1]) / 2
    df = np.abs(freq_points[-1] - freq_points[0]) if freq_points.size > 1 else 0.01 # Make sure this isn't negative! A negative frequency width will cause errors in the C++ code of meep which is hard to identify.
    wlcen = 1 / fcen
    source_df = 4 * df
    source_freq_obj = mp.GaussianSource(fcen, fwidth=source_df)
    
    # Simulation geometry
    boundary_layer_width = boundary_layer_thickness(boundary_type, wlcen)
    if port_zspan is None:
        port_zspan = default_port_zspan(layer_stack_thickness)
    elif sim_is_3d and port_zspan <= 0:
        raise ValueError(f"port_zspan must be positive in 3D, got {port_zspan}")
    port_zspan = port_zspan if sim_is_3d else 0
    sim_xspan = active_comp_size[0] + 2*boundary_layer_width + xmargin_left + xmargin_right
    sim_yspan = active_comp_size[1] + 2*boundary_layer_width + ymargin_bot + ymargin_top
    sim_zspan = port_zspan + 2* boundary_layer_width + 0.5 + zmargin_top + zmargin_bot if sim_is_3d else 0
    cell_size = [sim_xspan, sim_yspan, sim_zspan]
    print(f"Estimated Memory Required: {np.prod(cell_size) * resolution**3 * 96 / 1024**3} GB")
    margin_displacement_vector = mp.Vector3(x=(xmargin_left-xmargin_right)/2, y=(ymargin_bot-ymargin_top)/2, z=(zmargin_bot-zmargin_top)/2 if sim_is_3d else 0)

    # Fail before anything expensive is built if the ports do not fit in the cell the caller asked for.
    validate_port_planes(comp.ports, cell_size, margin_displacement_vector, port_zspan, source_monitor_distance, monitor_size)

    # Add straight waveguides to the component's ports that extend to the edge of the simulation cell.
    sidewall_angle = 0
    optical_layer_depth = 0
    optical_port_layer_tuple = gf.get_layer_tuple(optical_port_layer)
    for layername, level in layer_stack.layers.items():
        if layer_tuple_of_level(level, layername) == optical_port_layer_tuple:
            sidewall_angle = level.sidewall_angle
            optical_layer_depth = level.thickness
    if optical_layer_depth == 0:
        raise ValueError(
            f"optical_port_layer {optical_port_layer} is not drawn by any layer stack level, so "
            "the port waveguide extensions cannot be sized. Layers in the stack: "
            f"{ {name: layer_tuple_of_level(level, name) for name, level in layer_stack.layers.items()} }."
        )
    sidewall_width = optical_layer_depth / np.tan(np.pi * np.abs(90-sidewall_angle) / 180)
    comp_with_extensions = add_waveguides_to_ports(comp, cell_size, margin_displacement_vector, sidewall_width, optical_port_layer)
    geom = get_meep_geometry_from_component(comp_with_extensions,
                                            layer_stack=layer_stack,
                                            materials=materials,
                                            is_3d=sim_is_3d,
                                            unpatterned_layers=unpatterned_layers,
                                            max_edge_len=max_edge_len,
                                            background_layer=background_layer,
                                            tilted_as_mesh=tilted_as_mesh)
    geom = [prism + margin_displacement_vector for prism in geom]
    # The medium outside every object: the background level's, or vacuum. Every simulation and mode solve
    # below has to use it, or the background level vanishes from it.
    default_material = get_meep_background_material(layer_stack, materials, background_layer)
    # bentmodes tests the geometry point by point from Python, and meep converts the object anew on every such
    # call: ~1 ms per point for a 576-triangle mesh against 0.09 ms for the matching prism. Its mode solves
    # therefore get the tilted layers as prisms. Their point tests agree with the meshes to below a nanometre on
    # smooth waveguides; libctl's error with long tilted prisms is in subpixel smoothing, which bentmodes does not
    # use (and tilted prisms with holes are off only near KLayout's cut line, which a port plane does not cross).
    bent_mode_geom = geom
    if tilted_as_mesh and bent_ports:
        bent_mode_geom = [obj + margin_displacement_vector for obj in get_meep_geometry_from_component(
            comp_with_extensions, layer_stack=layer_stack, materials=materials, is_3d=sim_is_3d,
            unpatterned_layers=unpatterned_layers, max_edge_len=max_edge_len, background_layer=background_layer)]
    
    # Store every unique input port.
    if symmetry_dict is not None and len(symmetry_dict) > 0:
        # In symmetry_dict's order, not a set's: a set of strings iterates in an order that changes
        # from process to process (Python randomizes string hashes), so MPI ranks would simulate
        # different input ports at once and mix their fields or desynchronize their collectives.
        unique_input_port_names = list(dict.fromkeys(port_pair[0] for port_pair in symmetry_dict.keys()))
        input_ports = {name : comp.ports[name] for name in unique_input_port_names}
    else:
        input_ports = comp.ports.get_all_named()

    # Planes of the ports inside bends, in meep cell coordinates.
    bent_planes = make_bent_port_planes(bent_ports or {}, comp.ports, input_ports, margin_displacement_vector,
                                        port_zspan, monitor_size)
    bent_modes = {}
    
    if run:
        # Record the incident field at each input port in a reference simulation, so it can be
        # loaded negated into that port's monitor and leave only the reflected wave behind.
        # meep can only cancel the two monitors against each other when they occupy the same
        # region of the same grid, so the reference simulation reuses this simulation's cell
        # size, resolution and port location exactly.
        if reflection_subtraction and not is_dispersive:
            port_reflection_flux = {}
            port_incident_coeffs = {}
            for input_port_name, input_port in input_ports.items():
                # Create the geometry for the flux recording simulation
                wg_comp = make_reflection_normalizing_sim_geom(comp,
                                                               input_port,
                                                               cell_size,
                                                               margin_displacement_vector,
                                                               optical_port_layer)
                # The reference waveguide has to sit in the same substrate and cladding as the device,
                # otherwise its port mode is not the device's and the subtraction removes the wrong field.
                meep_geom = get_meep_geometry_from_component(wg_comp,
                                                             layer_stack=layer_stack,
                                                             materials=materials,
                                                             is_3d=sim_is_3d,
                                                             unpatterned_layers=unpatterned_layers,
                                                             max_edge_len=max_edge_len,
                                                             background_layer=background_layer,
                                                             tilted_as_mesh=tilted_as_mesh)
                meep_geom = [prism + margin_displacement_vector for prism in meep_geom]
                port_plane_size = get_port_plane_size(input_port.width, port_zspan,
                                                      PortFacingDir.get_port_facing_direction(input_port.orientation).is_horizontal(),
                                                      monitor_size)
                # Run the flux recording simulation
                port_reflection_flux[input_port_name], port_incident_coeffs[input_port_name] = record_reflection_monitor_source_flux(
                    wg_comp,
                    resolution=resolution,
                    meep_geom=meep_geom,
                    default_material=default_material,
                    cell_size=cell_size,
                    source_freq_object=source_freq_obj,
                    bands=port_bands[input_port_name],
                    port_plane_size=port_plane_size,
                    source_monitor_distance=source_monitor_distance,
                    boundary_width=boundary_layer_width,
                    boundary_type=boundary_type,
                    freq_points=freq_points,
                    margin_displacement_vector=margin_displacement_vector,
                    sim_is_3d=sim_is_3d,
                    use_subpixel_smoothing=use_subpixel_smoothing,
                    subpixel_tol=subpixel_tol,
                    subpixel_maxeval=subpixel_maxeval,
                    is_dispersive=is_dispersive,
                    decay_threshold=decay_threshold,
                    plot=plot)
    sparams = {}
    for input_port_name, input_port in input_ports.items():
        input_bands = port_bands[input_port_name]
        for band in input_bands:
            # Define the input port's and the source object's location.
            input_port_location = mp.Vector3(x=input_port.center[0], y=input_port.center[1], z=0) + margin_displacement_vector
            input_port_facing_direction = PortFacingDir.get_port_facing_direction(input_port.orientation)
            source_meep_port_size = get_port_plane_size(input_port.width, port_zspan, input_port_facing_direction.is_horizontal(), monitor_size)
            source_kpoint = mp.Vector3()-input_port_facing_direction.to_meep_kpoint()
            source_actual_location = input_port_location + input_port_facing_direction.get_source_displacement_vector(source_monitor_distance)
            
            # Define the source and the simulation object
            sources = [mp.EigenModeSource(source_freq_obj,
                                        center=source_actual_location,
                                        size=source_meep_port_size,
                                        eig_kpoint=source_kpoint,
                                        eig_band=band)]
            simulation = mp.Simulation(cell_size=cell_size,
                                       resolution=resolution,
                                       geometry=geom,
                                       default_material=default_material,
                                       sources=sources,
                                       eps_averaging=use_subpixel_smoothing,
                                       subpixel_tol=subpixel_tol,
                                       subpixel_maxeval=subpixel_maxeval,
                                       dimensions=3 if sim_is_3d else 2,
                                       boundary_layers=boundary_layers(boundary_type, boundary_layer_width),
                                       )
            
            # Define the source port.
            source_port_monitor_region = mp.FluxRegion(center=input_port_location, size=source_meep_port_size)
            source_reflection_monitor = simulation.add_mode_monitor(freq_points, source_port_monitor_region)
            # The flux to negate is only recorded when the simulation is actually run.
            if run and reflection_subtraction and not is_dispersive:
                simulation.load_minus_mode_data(source_reflection_monitor, port_reflection_flux[input_port_name][band])
            
            # Create a monitor dictionary and add the source port to it.
            monitors = {}
            monitors[(input_port_name, input_port_name)] = [source_reflection_monitor, input_port_facing_direction]
            for target_port_name, target_port in comp.ports.get_all_named().items():
                # Skip the input port, which already has a monitor added to the dictionary for
                if target_port_name == input_port_name:
                    continue
                
                # Define the output port's location and FluxRegion.
                target_port_location = mp.Vector3(x=target_port.center[0], y=target_port.center[1], z=0) + margin_displacement_vector
                target_meep_port_facing_direction = PortFacingDir.get_port_facing_direction(target_port.orientation)
                target_meep_port_size = get_port_plane_size(target_port.width, port_zspan, target_meep_port_facing_direction.is_horizontal(), monitor_size)
                target_meep_port_region = mp.FluxRegion(center=target_port_location, size=target_meep_port_size, direction=mp.X if target_meep_port_facing_direction.is_horizontal() else mp.Y)
                
                # Add the output port to the monitor dictionary
                monitors[(input_port_name, target_port_name)] = [simulation.add_mode_monitor(freq_points, target_meep_port_region), target_meep_port_facing_direction]
            
            # Plot the simulation
            if plot:
                if sim_is_3d:
                    fig = plt.figure(figsize=(6,10))
                    ax1 = fig.add_subplot(3,1,1)
                    ax2 = fig.add_subplot(3,1,2)
                    ax3 = fig.add_subplot(3,1,3)
                    simulation.plot2D(ax=ax1, output_plane=mp.Volume(center=mp.Vector3(x=plot_cross_section_points.x), size=mp.Vector3(x=0,y=cell_size[1],z=cell_size[2])))
                    simulation.plot2D(ax=ax2, output_plane=mp.Volume(center=mp.Vector3(z=plot_cross_section_points.z), size=mp.Vector3(x=cell_size[0],y=cell_size[1],z=0)))
                    simulation.plot2D(ax=ax3, output_plane=mp.Volume(center=mp.Vector3(y=plot_cross_section_points.y), size=mp.Vector3(x=cell_size[0],y=0,z=cell_size[2])))
                else:
                    fig = plt.figure(figsize=(4,4))
                    ax = fig.add_subplot(1,1,1)
                    simulation.plot2D(ax=ax)
            # Run the simulation
            if run:
                simulation.run(until_after_sources=mp.stop_when_energy_decayed(dt=10, decay_by=decay_threshold))

                # Decompose every monitor into the bands of its own port, with the modes solved for the
                # wave leaving the device through it: meep's coefficient is only exact for waves travelling
                # along the wavevector the modes were solved for (see port_mode_coefficients).
                coefficients = {port_names: port_mode_coefficients(simulation, monitor_info[0], port_bands[port_names[1]],
                                                                   monitor_info[1].to_meep_kpoint())
                                for port_names, monitor_info in monitors.items()}
                alphas = {port_names: result.alpha.copy() for port_names, result in coefficients.items()}

                # At the input port the incident wave travels the other way and needs its own solve.
                excited_row = input_bands.index(band)
                in_index = input_port_facing_direction.backward_direction_index()
                if not (reflection_subtraction and not is_dispersive):
                    input_names = (input_port_name, input_port_name)
                    incident = port_mode_coefficients(simulation, monitors[input_names][0], input_bands,
                                                      mp.Vector3() - input_port_facing_direction.to_meep_kpoint()).alpha
                    # The reflection stays the outgoing solve's reading. Without reflection subtraction it
                    # carries a spurious floor: every solve reads a small part of the incident wave as a
                    # wave travelling the other way, about 1.8e-3 of the incident power at 10 px/um in LN
                    # and 9e-4 at 20 px/um for a 2D silicon strip, falling off as dx^4. The solve matched to
                    # the incident wave reads 1/cos^2(k dx) more of it than the outgoing solve does, so the
                    # outgoing solve is the better of the two (meep_checks/upstream/
                    # meep_counterpropagating_coefficients.py). Use reflection subtraction for reflections
                    # near that floor.
                    alphas[input_names][:, :, in_index] = incident[:, :, in_index]

                # Ports inside bends are decomposed into the bent waveguide's modes instead. meep's straight
                # modes at the same plane give the starting wavenumbers and a comparison.
                for port_names, monitor_info in monitors.items():
                    target_port_name = port_names[1]
                    if target_port_name not in bent_planes:
                        continue
                    target_bands = port_bands[target_port_name]
                    k_guesses = np.array([kpoint.norm() for kpoint in coefficients[port_names].kpoints]).reshape(len(target_bands), -1)
                    alphas[port_names], bent_modes[target_port_name], diagnostics = bent_mode_coefficients(
                        simulation, monitor_info[0], bent_planes[target_port_name], freq_points, target_bands,
                        resolution, bent_mode_geom, straight_alpha=coefficients[port_names].alpha,
                        exit_index=monitor_info[1].forward_direction_index(), k_guesses=k_guesses,
                        dispersive=is_dispersive, modes=bent_modes.get(target_port_name),
                        default_material=default_material)
                    if mp.am_master():
                        print(f"Bent port {target_port_name}, bands {target_bands}, mean over frequency: power in the bent "
                              f"modes / in the straight modes {np.round(diagnostics['bent_over_straight'].mean(axis=1), 5)}; "
                              f"meep / projected straight-mode power {np.round(diagnostics['calibration'].mean(axis=1), 5)}",
                              flush=True)

                # Get the incident coefficient of the excited band. With reflection subtraction
                # the input monitor no longer holds the incident wave, so the normalization comes
                # from the reference simulation that recorded it. Every output band is normalized
                # by this one coefficient: the power fed in is the power of the excited mode.
                if reflection_subtraction and not is_dispersive:
                    input_coeffs = port_incident_coeffs[input_port_name][band][excited_row]
                else:
                    input_coeffs = alphas[(input_port_name, input_port_name)][excited_row, :, in_index]

                if fluxes is not None:
                    for port_names, monitor_info in monitors.items():
                        fluxes[port_names, band] = np.asarray(mp.get_fluxes(monitor_info[0])) / np.abs(input_coeffs) ** 2

                # Get the eigenmode coefficients for the output modes in the direction the port is facing.
                for port_names, monitor_info in monitors.items():
                    port_facing_direction = monitor_info[1]
                    eig_coeffs = alphas[port_names][:, :, port_facing_direction.forward_direction_index()] / input_coeffs
                    sparams[port_names, band] = eig_coeffs
                    # Populate the rest of the sparameter dictionary with the eigenmode coefficient data if there are any applicable symmetries.
                    if symmetry_dict is not None and port_names in symmetry_dict:
                        for target_port_pair in symmetry_dict[port_names]:
                            sparams[target_port_pair, band] = eig_coeffs

                # Free this simulation's fields and structure before the next input port's is built; see
                # the matching comment in record_reflection_monitor_source_flux.
                simulation.reset_meep()

    return sparams
    
def make_reflection_normalizing_sim_geom(comp: gf.Component,
                                         input_port: gf.Port,
                                         cell_size: List[float],
                                         margin_displacement_vector: mp.Vector3,
                                         optical_port_layer: Tuple[int, int],
                                         padding: float = 2.0) -> gf.Component:
    """ Create the geometry for recording the input field at the input monitor.

        The reference simulation has to run in the same cell as the real simulation, at the same
        resolution, with the input port in the same place: meep can only cancel the recorded flux
        against the real monitor when both monitors cover the same region of the same Yee grid.
        A reference cell of its own size, however conveniently small, produces monitors that span
        a different number of pixels and makes load_minus_mode_data fail.

        The geometry is the device's own cross-section extended across the whole cell: every layer
        the component draws becomes a cell-spanning rectangle, except the optical port layer, which
        becomes a straight waveguide of the port's width running along the port's axis. That is what
        the port would see if the device under test were replaced by an infinite waveguide.

    Args:
        comp (gf.Component): The component being simulated, used to find which layers it draws.
        input_port (gf.Port): The gdsfactory Port used as input in the simulation.
        cell_size (List[float]): Meep simulation cell size of the real simulation.
        margin_displacement_vector (mp.Vector3): Displacement vector of the geometry due to unbalanced margins.
        optical_port_layer (Tuple[int, int]): The layout layer the optical ports of the component are on.
        padding (float, optional): Extra length drawn past each cell edge in um. Defaults to 2.0.

    Returns:
        gf.Component: A gdsfactory component of the waveguide to use for the input field recording,
                      carrying a single port 'o1' at the input port's location.
    """
    # Cell bounds in component coordinates: the geometry is shifted by the margin displacement
    # before it reaches meep, so undo that shift here to cover the whole cell.
    xmin = -cell_size[0] / 2 - margin_displacement_vector.x - padding
    xmax = cell_size[0] / 2 - margin_displacement_vector.x + padding
    ymin = -cell_size[1] / 2 - margin_displacement_vector.y - padding
    ymax = cell_size[1] / 2 - margin_displacement_vector.y + padding

    port_layer_tuple = gf.get_layer_tuple(optical_port_layer)
    background_layers = {gf.get_layer_tuple(layer) for layer in comp.layers} - {port_layer_tuple}

    # The cell is left unnamed so that this can be called once per input port without colliding
    # with an existing cell of the same name.
    wg_comp = gf.Component()
    for layer in background_layers:
        wg_comp.add_polygon([(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)], layer=layer)

    # The waveguide runs along the port's axis, through the port, spanning the whole cell.
    port_x, port_y = input_port.center[0], input_port.center[1]
    half_width = input_port.width / 2
    if PortFacingDir.get_port_facing_direction(input_port.orientation).is_horizontal():
        wg_box = [(xmin, port_y - half_width), (xmax, port_y - half_width),
                  (xmax, port_y + half_width), (xmin, port_y + half_width)]
    else:
        wg_box = [(port_x - half_width, ymin), (port_x + half_width, ymin),
                  (port_x + half_width, ymax), (port_x - half_width, ymax)]
    wg_comp.add_polygon(wg_box, layer=port_layer_tuple)

    # Add a port where the real simulation's input port is, to use for the monitor's location
    wg_comp.add_port(name='o1',
                     center=(port_x, port_y),
                     width=input_port.width,
                     orientation=input_port.orientation,
                     layer=port_layer_tuple,
                     cross_section=gf.cross_section.cross_section(width=input_port.width, layer=port_layer_tuple))
    return wg_comp

def record_reflection_monitor_source_flux(component: gf.Component,
                                          resolution: float,
                                          meep_geom: List[mp.Prism],
                                          cell_size: Tuple[float],
                                          source_freq_object: mp.SourceTime,
                                          bands: Union[Iterable[int], int],
                                          port_plane_size: mp.Vector3,
                                          source_monitor_distance: float,
                                          boundary_width: float,
                                          freq_points: np.array,
                                          boundary_type: str = "pml",
                                          margin_displacement_vector: mp.Vector3 = mp.Vector3(),
                                          default_material: Optional[mp.Medium] = None,
                                          sim_is_3d: bool = False,
                                          use_subpixel_smoothing: bool = True,
                                          subpixel_tol: float = 1e-4,
                                          subpixel_maxeval: int = 100000,
                                          is_dispersive: bool = True,
                                          decay_threshold: float = 1e-4,
                                          plot: bool = False,
                                          plot_cross_section_points: mp.Vector3 = mp.Vector3()) -> Dict[int, mp.simulation.FluxData]:
    """ Run a straight waveguide simulation to record the flux that should be negated and loaded into the input port's monitor
        to record more accurate reflection coefficients.

        The cell size, resolution, dimensionality, boundary layers and monitor placement must all
        match the simulation this flux will be subtracted from, otherwise the two monitors cover
        different regions of the grid and meep aborts inside load_minus_mode_data.

    Args: (Any non-specified arguments are the same as above for sim_component)
        port_plane_size (mp.Vector3): The size of the meep source and monitor planes, which has to
            match the plane used for the same port in the simulation this flux is subtracted from.
        default_material (mp.Medium, optional): The medium outside every object of meep_geom, which has to be the
            one of the simulation this flux is subtracted from. Defaults to None, i.e. vacuum.
        boundary_width (float): The width of the boundary layers in the meep simulation.
        boundary_type (str): "pml" or "absorber", as in the simulation this flux is subtracted from.
        margin_displacement_vector (mp.Vector3): Displacement vector of the geometry due to unbalanced margins.

    Returns:
        Dict[int, mp.simulation.FluxData]: The flux data for each eigenmode recorded in the straight waveguide.
    """

    if isinstance(bands, int):
        bands = [bands]
    assert len(component.ports) == 1
    input_port = component.ports['o1']
    center = input_port.center
    orientation = input_port.orientation

    input_port_direction = PortFacingDir.get_port_facing_direction(orientation)


    # The monitor goes where the real simulation's port monitor is, and the source
    # source_monitor_distance further out, exactly as sim_component places them.
    monitor_center = mp.Vector3(center[0], center[1], 0) + margin_displacement_vector
    source_center = monitor_center + input_port_direction.get_source_displacement_vector(source_monitor_distance)
    meep_port_size = port_plane_size

    monitor_region = mp.FluxRegion(center=monitor_center,
                                   size=meep_port_size)

    boundaries = boundary_layers(boundary_type, boundary_width)

    flux_data_per_band = {}
    incident_coeffs_per_band = {}
    for bandnum in bands:
        sources = [mp.EigenModeSource(src=source_freq_object,
                                center=source_center,
                                size=meep_port_size,
                                eig_band=bandnum,
                                eig_kpoint=mp.Vector3()-input_port_direction.to_meep_kpoint()
                                )]

        sim = mp.Simulation(resolution=resolution,
                            cell_size=cell_size,
                            geometry=meep_geom,
                            default_material=default_material or mp.Medium(),
                            sources=sources,
                            eps_averaging=use_subpixel_smoothing,
                            subpixel_tol=subpixel_tol,
                            subpixel_maxeval=subpixel_maxeval,
                            boundary_layers=boundaries,
                            dimensions=3 if sim_is_3d else 2
                            )
        
        flux_monitor = sim.add_mode_monitor(freq_points, monitor_region)

        if plot:
            fig = plt.figure(figsize=(6,10))
            ax1 = fig.add_subplot(3,1,1)
            ax2 = fig.add_subplot(3,1,2)
            ax3 = fig.add_subplot(3,1,3)
            sim.plot2D(ax=ax1, output_plane=mp.Volume(center=mp.Vector3(x=plot_cross_section_points.x), size=mp.Vector3(x=0,y=cell_size[1],z=cell_size[2])))
            sim.plot2D(ax=ax2, output_plane=mp.Volume(center=mp.Vector3(z=plot_cross_section_points.y), size=mp.Vector3(x=cell_size[0],y=cell_size[1],z=0)))
            sim.plot2D(ax=ax3, output_plane=mp.Volume(center=mp.Vector3(y=plot_cross_section_points.z), size=mp.Vector3(x=cell_size[0],y=0,z=cell_size[2])))
    
        sim.run(until_after_sources=mp.stop_when_energy_decayed(dt=10, decay_by=decay_threshold))

        flux_data_per_band[bandnum] = sim.get_flux_data(flux_monitor)
        # The incident coefficient has to be read here as well. Once this flux is subtracted from
        # the real simulation's input monitor, that monitor no longer carries the incident wave and
        # cannot be used to normalize the s-parameters.
        # The modes are solved for the incident wave's direction of travel, into the device, for an
        # exact reading (see port_mode_coefficients).
        incident_coeffs_per_band[bandnum] = port_mode_coefficients(
            sim, flux_monitor, bands, mp.Vector3() - input_port_direction.to_meep_kpoint()
        ).alpha[:, :, input_port_direction.backward_direction_index()]
        # A meep Simulation sits in a reference cycle, so it outlives this function until Python's
        # cyclic garbage collector happens to run, which it rarely does while meep is time stepping.
        # Its fields and structure are freed here instead: otherwise the next reference or device
        # simulation is built next to it, and two full 3D cells ran out of memory (job 15098603).
        # The flux data and coefficients above are copies and stay valid.
        sim.reset_meep()

    return flux_data_per_band, incident_coeffs_per_band