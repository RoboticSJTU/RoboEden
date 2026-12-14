"""Place onto the connected floor patch inside a recessed drawer."""
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from roboeden_action_tools.box_perception import box_points
from roboeden_pointcloud import fit_support_plane
from .place_on_horizontal_surface import _place


def dispatch_drawer_placement(controller, request):
    """Choose a supported geometry mode after the controller has recorded the original request."""
    from pydantic import ValidationError
    from ..contracts import DrawerPlaceRequest, DrawerPlacementRequest
    from .drawer_placement import place_in_open_drawer as place_by_panel

    detailed = (request.floor_hints, request.front_hints, request.interior_hints)
    execute = place_in_open_drawer
    try:
        floor = request.destination_hints
        if any(group is not None for group in detailed):
            if floor is not None:
                return dict(status="not_executed", reason="drawer_hint_forms_conflict")
            panel = DrawerPlacementRequest(floor_hints=request.floor_hints, front_hints=request.front_hints,
                                           interior_hints=request.interior_hints)
            floor = panel.floor_hints
        targeted = DrawerPlaceRequest(destination_hints=floor, destination=request.destination,
                                     preferred_center_hint=request.preferred_center_hint)
        if request.front_hints is not None and request.preferred_center_hint is None:
            execute, targeted = place_by_panel, panel
    except ValidationError:
        return dict(status="not_executed", reason="invalid_drawer_placement_hints")
    return execute(controller, targeted)


def drawer_floor(observed, scene, seed_points, preferred_hint):
    up = observed.T_world_root[2, :3]
    fit = fit_support_plane(seed_points, gravity_axis=up, distance_tolerance=.003)
    if fit is None or len(fit.inlier_indices) < 8:
        raise ValueError("drawer_floor_not_found")
    normal, offset = fit.plane[:3], fit.plane[3]
    # The floor region extends past the image hint, while isolated surfaces at
    # the same elevation may belong to other objects or the outer front face.
    slab = scene[abs(scene @ normal + offset) <= .0035]
    tree = cKDTree(slab)
    graph = tree.sparse_distance_matrix(tree, max_distance=.012, output_type="coo_matrix")
    _, labels = connected_components(graph, directed=False)
    _, seeds = tree.query(seed_points[fit.inlier_indices])
    floor = slab[labels == np.bincount(labels[seeds]).argmax()]
    if len(floor) < 30:
        raise ValueError("drawer_floor_not_found")
    preferred = None
    if preferred_hint is not None:
        ids, _ = box_points(observed, floor, {preferred_hint.camera_id: preferred_hint.bbox_xyxy})
        if len(ids):
            preferred = np.median(floor[ids], axis=0)
    return floor, preferred


def place_in_open_drawer(controller, request):
    return _place(controller, request, annular=False, drawer=True)


def drawer_region(scene, floor, up):
    """Estimate the interior polygon from the floor and long, upright wall faces.

    A front wall can occlude much of the visible floor. Extend its observed
    boundary only to a measured retaining wall spanning the floor cross-section.
    """
    from scipy.spatial import ConvexHull
    from roboeden_action_tools.placement import _align_vectors
    basis = _align_vectors([0, 0, 1], up)[:, :2]
    xy = floor @ basis
    hull = ConvexHull(xy)
    edges = np.diff(xy[np.r_[hull.vertices, hull.vertices[0]]], axis=0)
    directions = edges / np.linalg.norm(edges, axis=1)[:, None]
    def robust_area(direction):
        axes = np.column_stack((direction, [-direction[1], direction[0]]))
        return np.prod(np.ptp(np.quantile(xy @ axes, [.04, .96], axis=0), axis=0))
    direction = min(directions, key=robust_area)
    axes = basis @ np.column_stack((direction, [-direction[1], direction[0]]))
    xy = floor @ axes
    lo, hi = np.quantile(xy, [.03, .97], axis=0)
    height = np.median(floor @ up)
    dz = scene @ up - height
    walls = scene[(dz > .008) & (dz < .115)]
    coords, heights = walls @ axes, walls @ up - height
    observed = []
    for dim in (0, 1):
        cross = 1 - dim
        cross_span = hi[cross] - lo[cross]
        central = (coords[:, cross] > lo[cross] + .12 * cross_span) & (
                   coords[:, cross] < hi[cross] - .12 * cross_span)
        for sign in (-1, 1):
            edge = lo[dim] if sign == -1 else hi[dim]
            q = coords[:, dim]
            candidates = central & (sign * (q - edge) > -.018) & (sign * (q - edge) < .12)
            bins = np.floor((q[candidates] - edge) / .008).astype(int)
            surfaces = []
            for b in np.unique(bins):
                rows = np.flatnonzero(candidates)[bins == b]
                # Broad cross-section and vertical spread must occur together,
                # rejecting narrow side edges and horizontal cabinet overhangs.
                slices = np.array_split(rows[np.argsort(coords[rows, cross])], 4)
                if (len(rows) >= 20 and np.ptp(coords[rows, cross]) > .58 * cross_span
                    and all(len(s) and np.ptp(heights[s]) > .014 for s in slices)):
                    coord = float(np.median(q[rows]))
                    # A vertical retaining plane spans a common height band
                    # along its width. Adjacent loaded objects can give a broad
                    # projection yet share almost no upright area.
                    shared_height = min(np.quantile(heights[s], .90) for s in slices) - max(
                        np.quantile(heights[s], .10) for s in slices)
                    if shared_height >= .010:
                        surfaces.append((-round(shared_height / .006), abs(coord - edge),
                                         coord, float(np.quantile(heights[rows], .95))))
            if surfaces:
                _, _, wall, wall_height = min(surfaces)
                inner = wall - sign * .016
                if sign == -1:
                    lo[dim] = min(edge, inner)
                else:
                    hi[dim] = max(edge, inner)
                observed.append(dict(axis=dim, sign=sign, wall=wall, height_m=wall_height))
    corners = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    return corners @ axes.T + height * up, observed
