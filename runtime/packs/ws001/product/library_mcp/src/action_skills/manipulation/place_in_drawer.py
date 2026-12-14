"""Release a compact payload inside the observed open span of a shallow drawer."""
import numpy as np
from scipy.spatial.transform import Rotation
from roboeden_pointcloud import fit_support_plane
from roboeden_action_tools.geometry import PlanningGeometry, without
from roboeden_action_tools.placement import _align_vectors
from roboeden_action_tools.place_planning import plan_placement

from ._motion import planning_snapshot
from .place_on_horizontal_surface import _execute_place, _observe_payload
from .slide_geometry import _hint_points, _face_axis


def _aperture(snap, scene, request):
    up = snap.T_world_root[:3,:3].T @ np.array([0., 0., 1.])
    front = _hint_points(snap, scene, request.front_hints)
    floor = _hint_points(snap, scene, request.floor_hints)
    support = fit_support_plane(floor, gravity_axis=up, distance_tolerance=.003)
    if support is None or len(support.inlier_indices) < 12:
        raise ValueError("drawer_floor_depth_insufficient")
    floor = floor[support.inlier_indices]
    floor_z = np.median(floor @ up)
    # Exclude the broad horizontal desk, floor and cabinet top before
    # fitting the vertical face in the axis-aligned image bounding box.
    heights = front @ up
    z_bins = np.round(heights / .002).astype(int)
    _, inverse, counts = np.unique(z_bins, return_inverse=True, return_counts=True)
    uprights = front[(heights > floor_z+.004) & (counts[inverse] < .07*len(front))]
    if len(uprights) < 12:
        raise ValueError("insufficient_upright_front_face")
    side = _face_axis(uprights, up)
    inward = np.cross(up, side)
    # Choose the densest vertical face. The full box can also include the
    # knob, exposed floor and a triangular patch of desk beside each end.
    front = uprights
    depths = front @ inward
    bins = np.round(depths/.003).astype(int)
    values, counts = np.unique(bins, return_counts=True)
    plane = np.median(depths[bins == values[counts.argmax()]])
    panel = front[abs(depths-plane) < .0035]
    if np.median(floor @ inward) < plane:
        inward = -inward
        plane = -plane
    left, right = np.quantile(panel @ side, [.005, .995])
    rim_z = np.quantile(panel @ up, .99)
    # The near edge of *visible* interior floor is a conservative extent
    # estimate for the aperture on its front side, including behind the lip.
    far = np.quantile(floor @ inward, .20)
    if far <= plane or rim_z <= floor_z+.006:
        raise ValueError("front_panel_and_floor_do_not_define_open_drawer")
    return up, side, inward, plane, far, left, right, floor_z, rim_z, np.median(floor @ side)


def _release_poses(aperture, payload, snap, scene):
    up, side, inward, front, far, left, right, floor_z, rim_z, preferred = aperture
    eef = snap.T_root_eef
    points = payload["support_points"]
    local = (points-eef[:3,3]) @ eef[:3,:3]
    center = (local.min(axis=0)+local.max(axis=0))/2
    level = _align_vectors(payload["support_normal"], up) @ eef[:3,:3]
    offsets = (local-center) @ level.T
    flat = offsets - (offsets@up)[:,None]*up
    radius = np.linalg.norm(flat, axis=1).max()
    margin = radius+.005
    if far-front <= 2*margin or right-left <= 2*margin:
        raise ValueError("insufficient_observed_open_drawer_span")
    # Favor the selected lateral side. Keep the complete falling footprint
    # off the front/side walls and the projected edge toward the housing.
    along = np.linspace(front+margin, far-margin, 5)[1:-1]
    lateral = np.unique(np.clip(np.r_[preferred, np.linspace(left+margin, right-margin, 13)],
                                left+margin, right-margin))
    relevant = scene[(scene@up > floor_z+.004) & (scene@up < rim_z-.004)]
    sites = []
    for a in along:
        for b in np.unique(lateral):
            site = a*inward+b*side
            distance = np.hypot(relevant@inward-a, relevant@side-b)
            near = relevant[distance < radius+.002]
            # A low retained object can support part of a second payload.
            # Prefer an empty footprint and reject wall-height obstacles
            # or contents that would leave inadequate height below the rim.
            height = np.ptp(offsets @ up)
            highest = np.max(near @ up) if len(near) else floor_z
            if highest > min(floor_z + .45*(rim_z-floor_z), rim_z-height-.008):
                continue
            occupied = max(0., highest-floor_z)
            sites.append((3*occupied + abs(b-preferred)+.3*abs(a-along[1]), site))
    if not sites:
        raise ValueError("drawer_landing_zone_occupied")
    ordered = [entry[1] for entry in sorted(sites,key=lambda entry:entry[0])]
    # Two well-separated sites retain alternative reach without duplicating
    # essentially the same set of wrist orientations.
    sites = [ordered[0]]
    for candidate in ordered[1:]:
        if np.linalg.norm(candidate-sites[0]) > .009:
            sites.append(candidate)
            break
    poses, descriptions = [], []
    for index, site in enumerate(sites):
        for tilt in (0, 12, -12):
            lean = Rotation.from_rotvec(np.radians(tilt)*side).as_matrix() @ level
            for yaw in range(0,360,20):
                rotation = Rotation.from_rotvec(np.radians(yaw)*up).as_matrix() @ lean
                offset = (local-center) @ rotation.T
                low = np.min(offset@up)
                # Release just above the rim. Descent, jaw opening and exit
                # keep all observed walls, retained objects and the housing.
                dest = site + (rim_z+.006-low)*up
                pose = np.eye(4)
                pose[:3,:3] = rotation
                pose[:3,3] = dest - rotation @ center
                poses.append(pose)
                descriptions.append(dict(site_index=index, target_root=dest.tolist(),
                                         yaw_deg=yaw, tilt_deg=tilt))
    return np.array(poses), np.full(len(poses), .045), dict(
        samples=descriptions, front=front, interior_limit=far, left=left, right=right,
        floor_z=floor_z, rim_z=rim_z, footprint_radius=radius, sites=[s.tolist() for s in sites])


def place_in_open_drawer(controller, request):
    snap = controller.capture_views()
    controller.set_phase("drawer_destination_geometry")
    payload, refinement, base = _observe_payload(controller, snap, drawer=True)
    scene = without(base.pointcloud, payload["cluster_points"])
    try:
        aperture = _aperture(snap, scene, request)
        controller.log.record("drawer_aperture",dict(zip(
            ("up","side","inward","front","far","left","right","floor_z","rim_z","preferred"),
            [np.asarray(v).tolist() for v in aperture])))
        candidates = _release_poses(aperture, payload, snap, scene)
    except ValueError as error:
        return dict(status="not_executed", reason=str(error), refinement=refinement)
    snapshot = planning_snapshot(controller.robot, snap, "close")
    env = PlanningGeometry(controller.robot, snapshot, scene, payload["cluster_points"],
                           point_radius=base.point_radius, updatable_pointcloud=True,
                           attachment=payload["attachment"])
    controller.set_phase("drawer_release_planning")
    solution, diag = plan_placement(
        controller.robot, snapshot, config_path=controller.config_path,
        motion=controller.motion_settings, environment=env, payload=payload,
        opening_candidates=candidates, retreat_m=controller.settings.retreat_m,
        timing=controller.timing, directory=controller.diagnostic_directory, debug=controller.debug)
    controller.log.record("planning",diag)
    if solution is None:
        return dict(status="not_executed",reason=diag.get("reason","no_complete_drawer_release"))
    return dict(_execute_place(controller,payload,solution,settle=True), selected=diag["selected_sample"])
