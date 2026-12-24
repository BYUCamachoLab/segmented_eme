"""gdsfactory components and layer stacks as Meep geometry: polygons extruded into prisms, and layers with tilted
sidewalls as triangle meshes. Vendored from the authors' lab code for the FDTD references of this repository."""
import warnings
from typing import Union, Optional, Sequence
import numpy as np
import klayout.db as kdb
import mapbox_earcut
import trimesh
import meep as mp
import gdsfactory as gf
from gdsfactory.technology import DerivedLayer, LayerStack, LayerLevel, LogicalLayer
from gdsfactory.typings import ComponentSpec
from gdsfactory.pdk import get_layer_stack

LayerTuple = tuple[int, int]
MaterialDict = dict[Union[LayerTuple, str], mp.Medium]
Materials = Optional[Union[MaterialDict, mp.Medium, float]]

# Meep resolves overlapping objects by giving precedence to the object that appears
# LAST in the geometry list, while gdsfactory gives precedence to the LOWEST
# mesh_order. Layers are therefore emitted from highest mesh_order to lowest.
def _ordered_layer_names(layer_stack: LayerStack) -> list[str]:
    """Returns layer_stack keys ordered so that the highest priority layer is emitted last.

    Args:
        layer_stack (LayerStack): Layer stack to order.

    Returns:
        list[str]: Layer names sorted by descending mesh_order.
    """
    return sorted(layer_stack.layers, key=lambda name: -layer_stack.layers[name].mesh_order)


def layer_tuple_of_level(level: LayerLevel, layername: str = "") -> LayerTuple:
    """Returns the concrete (layer, datatype) tuple that a layer stack level draws on.

    Handles the three shapes a LayerLevel.layer can take in gdsfactory 9: a LogicalLayer,
    a DerivedLayer (a boolean expression, whose polygons land on level.derived_layer), or
    a plain tuple.

    Args:
        level (LayerLevel): Layer stack level to resolve.
        layername (str): Name of the level, used for error messages.

    Returns:
        LayerTuple: The (layer, datatype) tuple holding this level's polygons.
    """
    layer = level.layer
    if isinstance(layer, DerivedLayer):
        if level.derived_layer is None:
            raise ValueError(
                f"Layer stack level {layername!r} is a DerivedLayer but has no derived_layer "
                "set, so its polygons have nowhere to land. Set derived_layer on the LayerLevel."
            )
        layer = level.derived_layer
    if isinstance(layer, LogicalLayer):
        layer = layer.layer
    if layer is None:
        raise ValueError(f"Layer stack level {layername!r} has no layer.")
    return gf.get_layer_tuple(layer)


def _resolve_material(
    materials: Materials,
    layer_tuple: LayerTuple,
    material_name: Optional[str],
    layername: str,
) -> mp.Medium:
    """Returns the meep medium to use for one layer stack level.

    Args:
        materials (Materials): A single medium or refractive index applied to every layer, or a
            dict keyed by (layer, datatype) tuple or by LayerLevel.material name. None means vacuum.
        layer_tuple (LayerTuple): The level's (layer, datatype) tuple.
        material_name (str | None): The level's LayerLevel.material, if set.
        layername (str): Name of the level, used for error messages.

    Returns:
        mp.Medium: Medium for this level.
    """
    if materials is None:
        return mp.Medium()
    if isinstance(materials, mp.Medium):
        return materials
    if isinstance(materials, (int, float)):
        return mp.Medium(index=float(materials))
    if not isinstance(materials, dict):
        raise TypeError(
            f"materials must be None, an mp.Medium, a refractive index, or a dict, "
            f"got {type(materials).__name__}."
        )
    if layer_tuple in materials:
        return materials[layer_tuple]
    if material_name is not None and material_name in materials:
        return materials[material_name]
    raise KeyError(
        f"No material for layer stack level {layername!r} (layer {layer_tuple}, "
        f"material {material_name!r}). The material dict is keyed by "
        f"{sorted(map(str, materials))}."
    )


# Offset of the vertices _subdivide_long_edges inserts, in um, alternately outward and inward.
_SUBDIVISION_OFFSET = 1e-6

# Half-height in um of the slab that stands in for a semi-infinite layer stack level (thickness
# +/-inf, e.g. a buried oxide or cladding that runs out of the cell). Passed to meep as it is, such
# a level gets a block centre of -inf + inf/2 = nan (or inf), and libctl then leaves the block out
# entirely, so the layer silently renders as vacuum. Clipped to this extent it renders correctly.
_SEMI_INFINITE_EXTENT = 1e4

# Gaps between unpatterned slabs thinner than this (um) are rounding, not layers; see _uncovered_z_ranges.
_Z_GAP_TOLERANCE = 1e-9

# Height in um of the prisms that stand for patterned layers in 2D. They are centred on the 2D
# simulation plane z = 0. Meep's subpixel averaging takes the interface normal from libctl, which
# returns the normal of the prism face nearest the point (normal_to_prism in libctl's geom.c), and
# averages the field component along that normal harmonically and the others arithmetically.
# With the prisms' vertices at z = 0 and height mp.inf, the plane would be the prisms' bottom face,
# so at every pixel the nearest face would be the floor and every in-plane edge would be smoothed as
# if its normal were z: the component normal to an edge would get the arithmetic mean. Centred, the
# floor and ceiling are half this height away, farther than the side faces from the centre of any interface pixel at resolutions
# above sqrt(2) / _PRISM_HEIGHT_2D px/um. Do not make the height mp.inf: centred on z = 0, an
# infinite prism's slanted edges are misplaced entirely (libctl's arithmetic then mixes infinities).
_PRISM_HEIGHT_2D = 2.0


def _level_z_range(level: LayerLevel) -> tuple[float, float]:
    """Returns the bottom and top of a layer stack level in um.

    A negative thickness grows downwards from zmin. Semi-infinite levels are clipped to
    +/-_SEMI_INFINITE_EXTENT.

    Args:
        level (LayerLevel): Layer stack level.

    Returns:
        tuple[float, float]: (bottom, top) in um, bottom <= top.
    """
    zstart = float(level.zmin)
    zend = zstart + float(level.thickness)
    return max(min(zstart, zend), -_SEMI_INFINITE_EXTENT), min(max(zstart, zend), _SEMI_INFINITE_EXTENT)


def _uncovered_z_ranges(ranges: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Returns the parts of [-_SEMI_INFINITE_EXTENT, _SEMI_INFINITE_EXTENT] that no range covers.

    Args:
        ranges (Sequence[tuple[float, float]]): (bottom, top) z ranges in um.

    Returns:
        list[tuple[float, float]]: Uncovered (bottom, top) ranges, bottom to top. Gaps thinner
            than _Z_GAP_TOLERANCE are ignored.
    """
    gaps = []
    covered_to = -_SEMI_INFINITE_EXTENT
    for bottom, top in sorted(ranges):
        if bottom > covered_to + _Z_GAP_TOLERANCE:
            gaps.append((covered_to, bottom))
        covered_to = max(covered_to, top)
    if covered_to < _SEMI_INFINITE_EXTENT - _Z_GAP_TOLERANCE:
        gaps.append((covered_to, _SEMI_INFINITE_EXTENT))
    return gaps


def get_meep_background_material(
    layer_stack: Optional[LayerStack],
    materials: Materials,
    background_layer: Optional[str],
) -> mp.Medium:
    """Returns the medium to pass as meep's default_material alongside get_meep_geometry_from_component.

    Args:
        layer_stack (LayerStack | None): Layer stack the geometry is built from. Defaults to the
            active PDK's layer stack.
        materials (Materials): The materials passed to get_meep_geometry_from_component.
        background_layer (str | None): The background_layer passed to
            get_meep_geometry_from_component, or None.

    Returns:
        mp.Medium: The background level's medium, or vacuum (meep's own default) if
            background_layer is None.
    """
    if background_layer is None:
        return mp.Medium()
    layer_stack = layer_stack or get_layer_stack()
    if background_layer not in layer_stack.layers:
        raise ValueError(
            f"background_layer {background_layer!r} is not in the layer stack. "
            f"Available layers: {sorted(layer_stack.layers)}."
        )
    level = layer_stack.layers[background_layer]
    return _resolve_material(
        materials, layer_tuple_of_level(level, background_layer), level.material, background_layer
    )


def _subdivide_long_edges(points: np.ndarray, max_edge_len: float) -> np.ndarray:
    """Inserts vertices so that no edge of a closed contour is longer than max_edge_len.

    libctl (4.7.1, meep 1.34) renders long prism edges bulged outward, by up to ~0.1 um at the
    middle of a 100 um edge and vanishing at its ends. Meep clips the bulge to the prism's
    bounding box, which hides it on edges that lie on the box, but elsewhere, and on any
    tilted sidewall, it widens the waveguide. Splitting long edges removes the bulge.

    The inserted vertices cannot be exactly collinear with their edge: libctl builds a tilted
    prism's top face by intersecting adjacent offset edges, and two parallel edges give NaN
    vertices that empty the prism, or make libctl exit with "degenerate plane in
    project_point_into_plane" during subpixel averaging. Each inserted vertex is therefore pushed
    off its edge by _SUBDIVISION_OFFSET, which is far below any simulation resolution. The sign of
    the offset alternates along the edge: shifting every inserted vertex the same way would leave
    them all on one line parallel to the edge, so any edge split into 3 or more pieces would still
    have collinear vertices.

    Args:
        points (np.ndarray): (N, 2) contour vertices in um.
        max_edge_len (float): Longest allowed edge in um.

    Returns:
        np.ndarray: (M, 2) contour vertices in um, M >= N, tracing the same outline.
    """
    next_points = np.roll(points, -1, axis=0)
    edges = next_points - points
    edge_lens = np.linalg.norm(edges, axis=1)
    n_pieces = np.maximum(np.ceil(edge_lens / max_edge_len).astype(int), 1)
    # The edge rotated by -90 degrees points outward on a counterclockwise contour.
    signed_area = 0.5 * np.sum(points[:, 0] * next_points[:, 1] - next_points[:, 0] * points[:, 1])
    orientation = 1.0 if signed_area > 0 else -1.0
    contour = []
    for start, edge, edge_len, n in zip(points, edges, edge_lens, n_pieces):
        contour.append(start)
        if n > 1:
            outward = orientation * np.array([edge[1], -edge[0]]) / edge_len
            fractions = np.arange(1, n) / n
            # +1, -1, +1, ... so that no three consecutive inserted vertices are collinear.
            signs = np.where(np.arange(n - 1) % 2 == 0, 1.0, -1.0)
            contour.extend(start + np.outer(fractions, edge) + _SUBDIVISION_OFFSET * np.outer(signs, outward))
    return np.array(contour)


def _prisms_from_polygon(
    polygon: kdb.Polygon,
    dbu: float,
    zmin: float,
    height: float,
    sidewall_rad: float,
    material: mp.Medium,
    decompose: bool,
    max_edge_len: float,
) -> list[mp.Prism]:
    """Converts one KLayout polygon into meep prisms.

    A meep Prism is a single closed contour and cannot represent a hole, so polygons with
    holes have to be rewritten. Two strategies are used, chosen by the sidewall angle:

    - Untilted prisms are split with KLayout's constrained convex decomposition. This is
      exact, holes included, and is far cheaper for meep to rasterize than one large
      contour, because the cost of a point-in-prism test is linear in the vertex count.
    - Tilted prisms cannot be split: each piece would taper away from its neighbours and
      open a wedge of background along every internal seam. They are emitted as a single
      contour instead, with holes stitched to the hull by KLayout's cut lines.

    Tilted prisms are only the fallback since 2026-11-09 (get_meep_geometry_from_component's
    tilted_as_mesh): libctl 4.7.1 smooths long curved ones wrongly, and misplaces points near
    the cut lines of ones with holes.

    Args:
        polygon (kdb.Polygon): Merged polygon in database units.
        dbu (float): Database unit, to convert to microns.
        zmin (float): Bottom of the prism in um.
        height (float): Prism height in um (_PRISM_HEIGHT_2D in 2D).
        sidewall_rad (float): Sidewall angle in radians.
        material (mp.Medium): Medium of the prism.
        decompose (bool): Allow convex decomposition of untilted prisms.
        max_edge_len (float): Longest prism edge in um; see _subdivide_long_edges.

    Returns:
        list[mp.Prism]: Prisms covering exactly the polygon's area.
    """
    polygon = polygon.dup()
    polygon.compress(True)
    if polygon.num_points() < 3:
        return []

    if sidewall_rad == 0 and decompose:
        contours = polygon.decompose_convex()
    else:
        contours = [polygon.to_simple_polygon()]

    prisms = []
    for contour in contours:
        points = np.array([(p.x, p.y) for p in contour.to_dtype(dbu).each_point()])
        if len(points) < 3:
            continue
        points = _subdivide_long_edges(points, max_edge_len)
        vertices = [mp.Vector3(x, y, zmin) for x, y in points]
        prisms.append(
            mp.Prism(
                vertices=vertices,
                height=height,
                sidewall_angle=sidewall_rad,
                material=material,
            )
        )
    return prisms


def _tilted_mesh_from_polygon(
    polygon: kdb.Polygon,
    dbu: float,
    zmin: float,
    height: float,
    sidewall_rad: float,
    material: mp.Medium,
) -> list[mp.Mesh]:
    """Converts one KLayout polygon into a closed triangle mesh with tilted sidewalls.

    The same solid as a meep Prism with this sidewall angle: the top face is the bottom one with
    every edge moved by height * tan(sidewall angle) towards the material (into the hull, away
    from the holes), each top vertex where two neighbouring moved edges meet. Unlike a Prism,
    whose point test costs time proportional to its vertex count everywhere in its bounding box,
    libctl searches a mesh through a bounding volume hierarchy. Holes are kept as holes, and the
    long-edge and collinear-vertex problems of libctl's tilted prisms (see _subdivide_long_edges)
    do not arise, so no vertices are inserted.

    Args:
        polygon (kdb.Polygon): Merged polygon in database units.
        dbu (float): Database unit, to convert to microns.
        zmin (float): Bottom of the solid in um.
        height (float): Height in um.
        sidewall_rad (float): Sidewall angle from vertical in radians; positive narrows the top.
        material (mp.Medium): Medium of the solid.

    Returns:
        list[mp.Mesh]: One mesh, or none for a polygon with fewer than 3 points.

    Raises:
        ValueError: If the taper turns an edge of the top face around, i.e. closes off part of
            the polygon, which a mesh cannot represent.
    """
    polygon = polygon.dup()
    polygon.compress(True)
    if polygon.num_points() < 3:
        return []
    dpolygon = polygon.to_dtype(dbu)
    rings = [np.array([(p.x, p.y) for p in dpolygon.each_point_hull()])]
    rings += [np.array([(p.x, p.y) for p in dpolygon.each_point_hole(i)]) for i in range(dpolygon.holes())]
    inset = height * np.tan(sidewall_rad)

    tops, material_sides = [], []
    for index, ring in enumerate(rings):
        edges = np.roll(ring, -1, axis=0) - ring
        directions = edges / np.linalg.norm(edges, axis=1)[:, None]
        left = np.column_stack([-directions[:, 1], directions[:, 0]])
        signed_area = 0.5 * np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1])
        # The material lies inside the hull and outside the holes.
        material_on_left = (signed_area > 0) == (index == 0)
        normals = left if material_on_left else -left
        # Vertex i joins edge i-1 and edge i; offset lines with unit normals a and b meet at
        # inset * (a + b) / (1 + a.b) from the original corner.
        before = np.roll(normals, 1, axis=0)
        top = ring + inset * (before + normals) / (1 + np.sum(before * normals, axis=1))[:, None]
        top_edges = np.roll(top, -1, axis=0) - top
        if np.any(np.sum(top_edges * edges, axis=1) <= 0):
            raise ValueError(
                f"A {np.degrees(sidewall_rad):.1f} degree sidewall over {height:g} um moves the edges by "
                f"{abs(inset):.3f} um, which closes off part of the polygon near "
                f"{tuple(np.round(ring[0], 3))} um; a mesh cannot represent that."
            )
        tops.append(top)
        material_sides.append(material_on_left)

    ring_ends = np.cumsum([len(ring) for ring in rings]).astype(np.uint32)
    n = int(ring_ends[-1])
    bottom_xy, top_xy = np.concatenate(rings), np.concatenate(tops)
    vertices = np.vstack([
        np.column_stack([bottom_xy, np.full(n, zmin)]),
        np.column_stack([top_xy, np.full(n, zmin + height)]),
    ])

    def cap(xy, offset, upward):
        triangles = mapbox_earcut.triangulate_float64(xy, ring_ends).reshape(-1, 3).astype(np.int64)
        a, b, c = (xy[triangles[:, k]] for k in range(3))
        counterclockwise = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]) > 0
        # Counterclockwise seen from above faces up; the top faces up and the bottom down.
        flip = counterclockwise != upward
        triangles[flip] = triangles[flip][:, ::-1]
        return triangles + offset

    sides = []
    for start, ring, material_on_left in zip(np.concatenate([[0], ring_ends[:-1]]), rings, material_sides):
        i = start + np.arange(len(ring))
        j = start + (np.arange(len(ring)) + 1) % len(ring)
        # The triangle (bottom i, bottom j, top j) faces right of the edge i -> j, i.e. out of the
        # material when the material is on its left.
        quads = np.column_stack([i, j, j + n, i + n]) if material_on_left else np.column_stack([j, i, i + n, j + n])
        sides.append(quads[:, [0, 1, 2]])
        sides.append(quads[:, [0, 2, 3]])
    triangles = np.vstack([cap(bottom_xy, 0, False), cap(top_xy, n, True)] + sides)

    # libctl warns and then treats an open or inconsistently wound mesh as empty, which would make
    # the waveguide vanish silently, so check before meep sees it.
    check = trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)
    if not (check.is_watertight and check.is_winding_consistent and check.volume > 0):
        raise RuntimeError(
            f"The tilted mesh of the polygon near {tuple(np.round(rings[0][0], 3))} um is not a closed, "
            f"outward-facing surface (watertight {check.is_watertight}, consistent "
            f"{check.is_winding_consistent}, volume {check.volume:.3g} um^3)."
        )
    return [
        mp.Mesh(
            vertices=[mp.Vector3(*v) for v in vertices],
            triangles=[tuple(int(k) for k in t) for t in triangles],
            material=material,
        )
    ]


def get_meep_geometry_from_component(
    component: ComponentSpec,
    layer_stack: Optional[LayerStack] = None,
    materials: Materials = None,
    is_3d: bool = False,
    unpatterned_layers: Optional[Sequence[str]] = None,
    simplify_tol: float = 0.0,
    decompose: bool = True,
    max_edge_len: float = 1.0,
    background_layer: Optional[str] = None,
    tilted_as_mesh: bool = True,
    **kwargs,
) -> list[mp.GeometricObject]:
    """Returns Meep geometry from a gdsfactory component, using the provided materials.

    Layers are emitted from highest mesh_order to lowest so that meep's last-object-wins
    rule reproduces gdsfactory's layer priority. Polygons with holes are handled exactly;
    see _prisms_from_polygon for how.

    Args:
        component (ComponentSpec): gdsfactory component to convert.
        layer_stack (LayerStack | None, optional): Layer stack of the platform to get geometry
            for. Defaults to the active PDK's layer stack.
        materials (Materials, optional): Medium for every layer. Either a single mp.Medium, a
            single refractive index, or a dict keyed by (layer, datatype) tuple or by
            LayerLevel.material name. Defaults to None, i.e. vacuum everywhere.
        is_3d (bool, optional): Renders the geometry in 3D if True. In 2D every patterned layer
            becomes an untilted prism centred on the plane z = 0 (see _PRISM_HEIGHT_2D for why it
            must not start at z = 0), unpatterned layers become infinite slabs, and sidewall angles
            are ignored. Defaults to False.
        unpatterned_layers (Sequence[str] | None, optional): Names of layer stack levels to emit
            as infinite slabs spanning the whole cell instead of reading their polygons. Use this
            for cladding, box and substrate rather than drawing them as full-area rectangles in
            the GDS: it is cheaper and cannot be clipped to the drawn area. Defaults to None.
        simplify_tol (float, optional): Polygon smoothing tolerance in um. Vertices that move the
            outline by less than this are dropped, which cuts meep's geometry setup time on
            curved shapes. Defaults to 0.0, i.e. no smoothing.
        decompose (bool, optional): Split untilted polygons into convex pieces. Defaults to True.
        max_edge_len (float, optional): Longest prism edge in um. Longer edges are split with
            extra vertices to work around libctl rendering long edges bulged outward; see
            _subdivide_long_edges. Defaults to 1.0.
        background_layer (str | None, optional): Name of one of the unpatterned_layers to leave
            out of the geometry, because the caller passes its medium to meep as default_material
            (see get_meep_background_material). Meep looks up which object holds every point it
            samples while it sets up epsilon; points that only this slab held then need no object
            test, which shortens the setup. Meant for a semi-infinite cladding or box. The cell
            renders the same: z ranges no slab covered, which were vacuum, get vacuum slabs, and
            levels that this slab hid entirely, emitted before it and inside its z range, are
            left out. A level emitted before it that it only partly hid raises a ValueError.
            Defaults to None, i.e. every unpatterned layer is a slab.
        tilted_as_mesh (bool, optional): In 3D, build each polygon of a layer with tilted
            sidewalls as a closed triangle mesh (see _tilted_mesh_from_polygon) instead of a meep
            Prism. Meshes are both faster and more accurate. A prism's point test costs time
            proportional to its vertex count everywhere in its bounding box, which for a long
            curved waveguide is most of the cell: 1.3 h of 512 ranks for the R = 100 um racetrack
            bend at 30 px/um, against under a minute as a mesh. And libctl 4.7.1 smooths a long
            curved tilted prism wrongly: edges tens of um away change its smoothed epsilon near
            the sidewalls and corners (the bend's TE0 n_eff at o1 came out 1.2e-3 high), while
            its point tests stay right. See simulations/racetrack_bend_and_pulley/meep_checks/
            prism_bug_check.py. A mesh cannot represent a taper that closes off part of a polygon
            and raises a ValueError instead of warning. max_edge_len does not apply to meshes.
            In 2D, and for untilted layers, prisms are used either way. Defaults to True.
        kwargs: keyword arguments for get_component settings.

    Returns:
        list[mp.GeometricObject]: Meep prisms and slabs that make up the geometry.
    """
    if simplify_tol < 0:
        raise ValueError(f"simplify_tol must be >= 0, got {simplify_tol}.")
    if max_edge_len <= 0:
        raise ValueError(f"max_edge_len must be > 0, got {max_edge_len}.")

    component = gf.get_component(component=component, **kwargs)
    layer_stack = layer_stack or get_layer_stack()
    if not layer_stack.layers:
        raise ValueError("The layer stack has no layers.")

    unpatterned = set(unpatterned_layers or ())
    unknown = unpatterned - set(layer_stack.layers)
    if unknown:
        raise ValueError(
            f"unpatterned_layers {sorted(unknown)} are not in the layer stack. "
            f"Available layers: {sorted(layer_stack.layers)}."
        )
    if background_layer is not None and background_layer not in unpatterned:
        raise ValueError(
            f"background_layer {background_layer!r} must be one of unpatterned_layers "
            f"{sorted(unpatterned)}: only a slab that fills whole planes can stand in for meep's "
            "default material."
        )
    # In 2D every level is infinite, so the background slab covered the whole plane.
    if background_layer is not None:
        background_range = (
            _level_z_range(layer_stack.layers[background_layer])
            if is_3d else (-_SEMI_INFINITE_EXTENT, _SEMI_INFINITE_EXTENT)
        )
    before_background = background_layer is not None
    slab_ranges = []

    component_with_booleans = layer_stack.get_component_with_derived_layers(component)
    dbu = component_with_booleans.kcl.dbu
    polygons_by_layer = component_with_booleans.get_polygons(by="tuple")
    smooth_dbu = int(round(simplify_tol / dbu))

    geometry: list[mp.GeometricObject] = []
    for layername in _ordered_layer_names(layer_stack):
        level = layer_stack.layers[layername]
        layer_tuple = layer_tuple_of_level(level, layername)

        # A negative thickness grows downwards from zmin; meep wants the bottom and a positive
        # height. Semi-infinite levels are clipped to a finite slab; see _SEMI_INFINITE_EXTENT.
        zbottom, ztop = _level_z_range(level)
        zmin, thickness = zbottom, ztop - zbottom
        if is_3d and thickness == 0:
            warnings.warn(f"Layer stack level {layername!r} has zero thickness, skipping it.")
            continue

        sidewall_deg = float(level.sidewall_angle)
        if not -90 < sidewall_deg < 90:
            raise ValueError(
                f"Layer stack level {layername!r} has sidewall_angle={sidewall_deg}, which must "
                "be strictly between -90 and 90 degrees."
            )

        # In 2D the slabs stay infinite in z, but the prisms are centred on the simulation plane
        # with a finite height; see _PRISM_HEIGHT_2D.
        height = thickness if is_3d else mp.inf
        prism_zmin, prism_height = (
            (zmin, thickness) if is_3d else (-_PRISM_HEIGHT_2D / 2, _PRISM_HEIGHT_2D)
        )
        sidewall_rad = np.deg2rad(sidewall_deg) if is_3d else 0.0

        polygons = polygons_by_layer.get(layer_tuple, [])
        if layername not in unpatterned and not polygons:
            continue

        if layername == background_layer:
            before_background = False
            continue
        if before_background:
            # Meep gives the last object containing a point precedence, so the background slab
            # used to cover this level wherever their z ranges meet; the default material never
            # covers anything.
            bottom, top = (zbottom, ztop) if is_3d else background_range
            if background_range[0] <= bottom and top <= background_range[1]:
                continue
            if min(top, background_range[1]) > max(bottom, background_range[0]):
                raise ValueError(
                    f"Layer stack level {layername!r} (z {bottom:g} to {top:g} um) is emitted "
                    f"before background_layer {background_layer!r} (z {background_range[0]:g} "
                    f"to {background_range[1]:g} um), which hides only part of it. As meep's "
                    "default material the background would hide none of it. Make the two levels "
                    "meet without overlapping, or leave background_layer unset."
                )

        material = _resolve_material(materials, layer_tuple, level.material, layername)

        if layername in unpatterned:
            geometry.append(
                mp.Block(
                    size=mp.Vector3(mp.inf, mp.inf, height),
                    center=mp.Vector3(0, 0, zmin + height / 2 if is_3d else 0),
                    material=material,
                )
            )
            slab_ranges.append((zbottom, ztop))
            continue

        # Merging is what turns separately drawn shapes into single polygons with holes,
        # and it drops the duplicate prisms that overlapping references would produce.
        region = kdb.Region()
        for polygon in polygons:
            region.insert(polygon)
        region.merge()

        inset = thickness * np.tan(abs(sidewall_rad))
        collapsed = False
        for polygon in region.each():
            if smooth_dbu > 0:
                polygon = polygon.smooth(smooth_dbu)
            box = polygon.bbox()
            if inset > 0 and inset >= min(box.width(), box.height()) * dbu / 2:
                collapsed = True
            if tilted_as_mesh and is_3d and sidewall_rad != 0:
                geometry.extend(
                    _tilted_mesh_from_polygon(polygon, dbu, zmin, height, sidewall_rad, material)
                )
                continue
            geometry.extend(
                _prisms_from_polygon(
                    polygon, dbu, prism_zmin, prism_height, sidewall_rad, material, decompose,
                    max_edge_len,
                )
            )
        if collapsed:
            warnings.warn(
                f"Layer stack level {layername!r} tapers by {inset:.3f} um over its "
                f"{thickness:.3f} um thickness, which closes off features narrower than "
                f"{2 * inset:.3f} um. Meep will render those as degenerate prisms."
            )

    if background_layer is not None and is_3d:
        # Points outside every object used to be vacuum and are now the background medium, so
        # z ranges that no slab covers are filled with vacuum. They go first, behind everything.
        gaps = _uncovered_z_ranges(slab_ranges + [background_range])
        geometry[:0] = [
            mp.Block(
                size=mp.Vector3(mp.inf, mp.inf, top - bottom),
                center=mp.Vector3(0, 0, (bottom + top) / 2),
                material=mp.Medium(),
            )
            for bottom, top in gaps
        ]

    if not geometry:
        drawn = sorted(str(gf.get_layer_tuple(layer)) for layer in component.layers)
        expected = sorted(
            str(layer_tuple_of_level(level, name)) for name, level in layer_stack.layers.items()
        )
        warnings.warn(
            f"No geometry was built for {component.name!r}. The component draws on layers "
            f"{drawn} and the layer stack covers {expected}."
        )
    return geometry
