"""Physical material overrides restricted to explicitly named fingertip pads."""

from pathlib import Path
import xml.etree.ElementTree as ET


def fingertip_shapes(robot, urdf_path, finger_joint_names):
    """Map named primitive pad collisions without changing other finger surfaces.

    A pad is a collision named ``*_pad_collision`` on a configured finger joint's
    child link. Unmarked robots keep their materials. Reject ambiguous native
    shape mappings rather than applying a material to the wrong collision.
    """
    document = ET.parse(Path(urdf_path)).getroot()
    children = {joint.find('child').get('link') for joint in document.findall('joint')
                if joint.get('name') in finger_joint_names}
    links = {link.name: link for link in robot.get_links()}
    selected = []
    for entry in document.findall('link'):
        name = entry.get('name')
        if name not in children:
            continue
        collisions = entry.findall('collision')
        indices = [i for i, collision in enumerate(collisions)
                   if collision.get('name', '').endswith('_pad_collision')]
        if not indices:
            continue
        shapes = links[name].get_collision_shapes()
        if (len(shapes) != len(collisions)
                or any(c.find('geometry/mesh') is not None for c in collisions)):
            raise ValueError('Ambiguous fingertip collision mapping: ' + name)
        selected.extend((name, collisions[i].get('name'), shapes[i]) for i in indices)
    return selected


def configure_fingertip_friction(robot, urdf_path, finger_joint_names, friction):
    """Set static/dynamic pad friction, retaining restitution and all geometry."""
    if friction is None:
        return
    from sapien.physx import PhysxMaterial

    for _, _, shape in fingertip_shapes(robot, urdf_path, finger_joint_names):
        material = shape.get_physical_material()
        shape.set_physical_material(PhysxMaterial(
            friction, friction, material.restitution))
