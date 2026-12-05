"""Export the installed LIBERO Panda (not a general MJCF -> URDF converter).

Run in setup/activate.sh environment. All output paths are relocatable.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import warnings
import xml.etree.ElementTree as ET
from xml.dom import minidom

import numpy as np
from scipy.spatial.transform import Rotation

from sim_bridge.backends.libero import LiberoBackend, LiberoConfig


def numbers(values):
    return ' '.join(format(float(v), '.17g') for v in values)


def rotation(quat):
    return Rotation.from_quat(np.asarray(quat)[[1, 2, 3, 0]])


def pose(pos, rot):
    t = np.eye(4)
    t[:3, :3] = rot
    t[:3, 3] = pos
    return t


def origin(parent, pos, quat):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        rpy = rotation(quat).as_euler('xyz')
    ET.SubElement(parent, 'origin', xyz=numbers(pos), rpy=numbers(rpy))


def write_xml(path, root):
    path.write_text(minidom.parseString(ET.tostring(root)).toprettyxml(indent='  '))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def urdf_fk(root, q):
    """Read serialized URDF origins independently of the MJCF exporter."""
    transforms = {'robot0_base': np.eye(4)}
    pending = list(root.findall('joint'))
    while pending:
        progressed = False
        for joint in pending[:]:
            parent = joint.find('parent').get('link')
            if parent not in transforms:
                continue
            o = joint.find('origin')
            t = pose(np.fromstring(o.get('xyz'), sep=' '),
                     Rotation.from_euler('xyz', np.fromstring(o.get('rpy'), sep=' ')).as_matrix())
            motion = np.eye(4)
            kind = joint.get('type')
            if kind != 'fixed':
                axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                value = q[joint.get('name')]
                if kind == 'revolute':
                    motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
                else:
                    motion[:3, 3] = axis * value
            transforms[joint.find('child').get('link')] = transforms[parent] @ t @ motion
            pending.remove(joint)
            progressed = True
        if not progressed:
            raise ValueError('Disconnected URDF tree')
    return transforms


def export(config, output, seed):
    import robosuite
    import mujoco
    from robosuite.utils.camera_utils import get_camera_intrinsic_matrix, get_camera_extrinsic_matrix

    output.mkdir(parents=True, exist_ok=False)
    backend = LiberoBackend(config)
    try:
        backend.reset(seed)
        sim = backend._env.sim
        m, d = sim.model, sim.data
        robot = backend._env.robots[0]
        source = ET.fromstring(robot.robot_model.get_xml())
        base = source.find('./worldbody/body')
        assert base.get('name') == 'robot0_base'
        # URDF describes only the arm and gripper, regardless of scene mount.
        bodies = [body for body in base.iter('body')
                  if not body.get('name', '').startswith('mount')]
        assets = Path(robosuite.__file__).parent / 'models/assets'
        source_dir = output / 'source'
        source_dir.mkdir()
        copied = {}
        missing_material_sidecars = []

        # Preserve original mesh bytes and directory structure, including OBJ sidecars.
        def copy_asset(src):
            src = Path(src).resolve()
            rel = Path('assets') / src.relative_to(assets)
            dest = output / rel
            if str(rel) not in copied:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(src), str(dest))
                copied[str(rel)] = hashlib.sha256(dest.read_bytes()).hexdigest()
                if src.suffix.lower() == '.obj':
                    for line in src.read_text().splitlines():
                        if line.startswith('mtllib '):
                            material = src.parent / line.split(maxsplit=1)[1]
                            if not material.exists():
                                # Upstream OBJ files refer to absent MTLs; MJCF supplies colors.
                                missing_material_sidecars.append(str(material.relative_to(assets)))
                            else:
                                copy_asset(material)
                elif src.suffix.lower() == '.mtl':
                    for line in src.read_text().splitlines():
                        if line.lstrip().startswith(('map_Kd ', 'map_Ka ', 'map_Ks ', 'map_Bump ', 'bump ')):
                            copy_asset(src.parent / line.split()[-1])
            return str(rel)

        meshes = {}
        for mesh in source.findall('./asset/mesh'):
            rel = copy_asset(mesh.get('file'))
            meshes[mesh.get('name')] = (rel, mesh.get('scale', '1 1 1'))
            mesh.set('file', '../' + rel)
        for texture in source.findall('./asset/texture'):
            if texture.get('file'):
                texture.set('file', '../' + copy_asset(texture.get('file')))
        write_xml(source_dir / 'assembled_robot.xml', source)
        originals = ['robots/panda/robot.xml', 'grippers/panda_gripper.xml']
        if robot.robot_model.default_mount == 'RethinkMount':
            originals.append('mounts/rethink_mount.xml')
        elif robot.robot_model.default_mount is None:
            originals.append('mounts/null_mount.xml')
        else:
            raise ValueError('Unsupported mount: ' + str(robot.robot_model.default_mount))
        for rel in originals:
            copy_asset(assets / rel)
        dist = Path(robosuite.__file__).parent.parent / 'robosuite-1.4.0.dist-info'
        shutil.copy2(str(dist / 'LICENSE'), str(source_dir / 'ROBOSUITE_LICENSE'))

        materials = {v.get('name'): v for v in source.findall('./asset/material')}
        urdf = ET.Element('robot', name='libero_panda')
        urdf.append(ET.Comment('Non-spherized URDF exported from installed LIBERO/robosuite MJCF. See README.'))
        effort = {}
        for actuator in source.findall('./actuator/*'):
            bounds = actuator.get('forcerange', actuator.get('ctrlrange', '0 0'))
            effort[actuator.get('joint')] = max(abs(float(v)) for v in bounds.split())
        parents = {child.get('name'): parent.get('name') for parent in bodies for child in parent.findall('body')}
        moving = []
        for body in bodies:
            name = body.get('name')
            bid = m.body_name2id(name)
            link = ET.SubElement(urdf, 'link', name=name)
            if m.body_mass[bid] > 0:
                inertia = ET.SubElement(link, 'inertial')
                origin(inertia, m.body_ipos[bid], m.body_iquat[bid])
                ET.SubElement(inertia, 'mass', value=str(m.body_mass[bid]))
                ix, iy, iz = m.body_inertia[bid]
                ET.SubElement(inertia, 'inertia', ixx=str(ix), iyy=str(iy), izz=str(iz), ixy='0', ixz='0', iyz='0')
            for geom in body.findall('geom'):
                gid = m.geom_name2id(geom.get('name'))
                collision = bool(m.geom_contype[gid] or m.geom_conaffinity[gid])
                element = ET.SubElement(link, 'collision' if collision else 'visual', name=geom.get('name'))
                assert not any(k in geom.attrib for k in ('fromto', 'euler', 'axisangle', 'xyaxes', 'zaxis'))
                origin(element, np.fromstring(geom.get('pos', '0 0 0'), sep=' '),
                       np.fromstring(geom.get('quat', '1 0 0 0'), sep=' '))
                geometry = ET.SubElement(element, 'geometry')
                kind = geom.get('type', 'sphere')
                size = np.fromstring(geom.get('size', ''), sep=' ')
                if kind == 'mesh':
                    rel, scale = meshes[geom.get('mesh')]
                    ET.SubElement(geometry, 'mesh', filename=rel, scale=scale)
                elif kind == 'box':
                    ET.SubElement(geometry, 'box', size=numbers(size * 2))
                elif kind == 'cylinder':
                    ET.SubElement(geometry, 'cylinder', radius=str(size[0]), length=str(size[1] * 2))
                elif kind == 'sphere':
                    ET.SubElement(geometry, 'sphere', radius=str(size[0]))
                else:
                    raise ValueError('Unsupported geometry: ' + kind)
                if not collision:
                    mat = materials.get(geom.get('material'))
                    rgba = geom.get('rgba', mat.get('rgba', '0.7 0.7 0.7 1') if mat is not None else '0.7 0.7 0.7 1')
                    ET.SubElement(ET.SubElement(element, 'material', name=geom.get('name') + '_material'), 'color', rgba=rgba)
            if name == 'robot0_base':
                continue
            joints = body.findall('joint')
            assert len(joints) <= 1, 'Only one scalar joint per body is supported'
            src_joint = joints[0] if joints else None
            kind, jname = 'fixed', name + '_fixed_joint'
            if src_joint is not None:
                jid = m.joint_name2id(src_joint.get('name'))
                assert np.allclose(m.jnt_pos[jid], 0), 'Nonzero joint anchor unsupported'
                assert m.jnt_type[jid] in (2, 3) and m.jnt_limited[jid]
                assert m.qpos0[m.jnt_qposadr[jid]] == 0, 'Nonzero reference unsupported'
                kind = 'prismatic' if m.jnt_type[jid] == 2 else 'revolute'
                jname = src_joint.get('name')
                moving.append(jname)
            joint = ET.SubElement(urdf, 'joint', name=jname, type=kind)
            ET.SubElement(joint, 'parent', link=parents[name])
            ET.SubElement(joint, 'child', link=name)
            origin(joint, m.body_pos[bid], m.body_quat[bid])
            if src_joint is not None:
                ET.SubElement(joint, 'axis', xyz=numbers(m.jnt_axis[jid]))
                ET.SubElement(joint, 'limit', lower=str(m.jnt_range[jid, 0]), upper=str(m.jnt_range[jid, 1]),
                              effort=str(effort[jname]), velocity='0.1' if kind == 'prismatic' else '1.0')
                ET.SubElement(joint, 'dynamics', damping=src_joint.get('damping', '0'), friction=src_joint.get('frictionloss', '0'))
        write_xml(output / 'robot.urdf', urdf)

        base_id = m.body_name2id('robot0_base')
        world_base = backend.get_observation().robot_base_pose_world
        assert backend.get_observation().robot_base_link == 'robot0_base'
        np.testing.assert_allclose(world_base, pose(d.body_xpos[base_id], d.body_xmat[base_id].reshape(3, 3)))
        cameras = []
        correction = np.diag([1., -1., -1., 1.])
        for name in config.cameras:
            cid = m.camera_name2id(name)
            assert m.cam_mode[cid] == 0, 'Only fixed cameras supported'
            parent = m.body_id2name(m.cam_bodyid[cid])
            local = pose(m.cam_pos[cid], rotation(m.cam_quat[cid]).as_matrix()) @ correction
            jid_names = []
            current = m.cam_bodyid[cid]
            while current:
                for jid in range(m.body_jntadr[current], m.body_jntadr[current] + m.body_jntnum[current]):
                    jid_names.append(m.joint_id2name(jid))
                current = m.body_parentid[current]
            world_camera = get_camera_extrinsic_matrix(sim, name)
            controlling_joint = jid_names[0] if jid_names else None
            joint_child = m.body_id2name(m.jnt_bodyid[m.joint_name2id(controlling_joint)]) if controlling_joint else None
            joint_child_camera = None
            if joint_child:
                child_id = m.body_name2id(joint_child)
                world_child = pose(d.body_xpos[child_id], d.body_xmat[child_id].reshape(3, 3))
                joint_child_camera = (np.linalg.inv(world_child) @ world_camera).tolist()
            parent_joint = next((j.get('name') for j in urdf.findall('joint')
                                 if j.find('child').get('link') == parent), None)
            cameras.append(dict(name=name, parent_link=parent, type='fixed' if parent == 'world' else 'eye_in_hand',
                intrinsics=dict(width=config.image_width, height=config.image_height,
                    model='pinhole', K=get_camera_intrinsic_matrix(sim, name, config.image_height, config.image_width).tolist(),
                    distortion_model='none', distortion_coefficients=[0., 0., 0., 0., 0.],
                    fovy_degrees=float(m.cam_fovy[cid]), principal_point_convention='robosuite: cx=width/2, cy=height/2'),
                attachment=dict(parent_joint=parent_joint,
                    controlling_joint=controlling_joint, controlling_joint_child_link=joint_child,
                    T_controlling_joint_child_camera=joint_child_camera,
                    joint_chain=list(reversed(jid_names))),
                extrinsics=dict(reference_frame=parent, T_parent_camera=local.tolist()),
                reference_world_pose=dict(T_world_camera=world_camera.tolist(),
                    T_camera_world=np.linalg.inv(world_camera).tolist(), dynamic=bool(jid_names))))
        reference_q = {name: float(d.qpos[m.jnt_qposadr[m.joint_name2id(name)]]) for name in moving}
        assert all(m.camera_name2id(c['name']) >= 0 for c in cameras)
        assert [image.name for image in backend._observation.images] == list(config.cameras)
        camera_config = dict(schema_version=2, robot='libero_panda', urdf='robot.urdf',
            robot_model_class=type(robot.robot_model).__name__,
            source_config=asdict(config), task_bddl=backend._task.bddl_file, seed=seed,
            conventions=dict(length='meter', angle='radian',
                transform='T_A_B maps homogeneous coordinates from B into A; matrices stored row-major',
                camera_axes='OpenCV optical: +X right, +Y down, +Z forward',
                image_origin='top-left, matches sim_bridge RGBDImage', depth='optical Z in meters',
                fk='T_world_camera(q) = T_world_base @ T_base_parent_link(q) @ T_parent_camera',
                fixed_camera='For parent_link=world, T_world_camera = T_parent_camera',
                projection='[u,v,1] ~ K @ (T_camera_world @ [x_world,y_world,z_world,1])[:3]'),
            base_link='robot0_base', initial_robot_base_pose_world=world_base.tolist(),
            urdf_includes_mount=False,
            arm_joint_names=list(robot.robot_model.joints), gripper_joint_names=list(robot.gripper.joints),
            controllable_joint_order=list(backend.robot_info.joint_names),
            joint_interface=dict(
                command_type='sim_bridge.JointPositionCommand',
                positions_semantics='absolute arm joint positions in radians followed by normalized gripper position in [0,1]',
                controllable_joint_order=list(backend.robot_info.joint_names),
                observation_joint_order=list(backend._observation.robot_state.joint_names),
                joint_mapping=[dict(command_index=i, simulator_joint=name, urdf_joint=name,
                    lower=float(backend.robot_info.joint_position_limits[i, 0]),
                    upper=float(backend.robot_info.joint_position_limits[i, 1]))
                    for i, name in enumerate(backend.robot_info.joint_names)],
                gripper_state_joint_order=list(robot.gripper.joints),
                gripper_state_unit='meter',
                gripper_command=dict(field='positions[-1]', dimension=1, range=[0.0, 1.0],
                    values={'0': 'fully closed', '1': 'fully open'},
                    note='Absolute normalized position; intermediate values interpolate native finger positions'),
                all_movable_urdf_joint_order=moving),
            reference_joint_positions=reference_q, cameras=cameras)
        write_json(output / 'cameras.json', camera_config)

        # Validate exported FK against actual MuJoCo, at reset and 32 random configurations.
        serialized = ET.parse(str(output / 'robot.urdf')).getroot()
        rng = np.random.RandomState(17)
        original_qpos = d.qpos.copy()
        max_body_error = max_camera_error = 0.
        for sample in range(33):
            q = reference_q.copy()
            if sample:
                for name in moving:
                    jid = m.joint_name2id(name)
                    q[name] = rng.uniform(*m.jnt_range[jid])
                    d.qpos[m.jnt_qposadr[jid]] = q[name]
            sim.forward()
            fk = urdf_fk(serialized, q)
            for body in bodies:
                name = body.get('name')
                bid = m.body_name2id(name)
                actual = pose(d.body_xpos[bid], d.body_xmat[bid].reshape(3, 3))
                max_body_error = max(max_body_error, float(np.max(np.abs(world_base @ fk[name] - actual))))
            for camera in cameras:
                local = np.asarray(camera['extrinsics']['T_parent_camera'])
                parent_link = camera['parent_link']
                predicted = local if parent_link == 'world' else world_base @ fk[parent_link] @ local
                actual = get_camera_extrinsic_matrix(sim, camera['name'])
                max_camera_error = max(max_camera_error, float(np.max(np.abs(predicted - actual))))
        d.qpos[:] = original_qpos
        sim.forward()
        assert max_body_error < 1e-10 and max_camera_error < 1e-10
        assert not any(link.get('name').startswith('mount') for link in serialized.findall('link'))
        for mesh in serialized.findall('.//mesh'):
            assert (output / mesh.get('filename')).is_file()
        # MuJoCo independently parses the URDF and loads all referenced assets.
        import copy
        check_root = copy.deepcopy(serialized)
        extension = ET.SubElement(check_root, 'mujoco')
        ET.SubElement(extension, 'compiler', strippath='false', discardvisual='false', fusestatic='false')
        check_path = output / '_validation.urdf'
        write_xml(check_path, check_root)
        try:
            parsed_model = mujoco.MjModel.from_xml_path(str(check_path))
            assert parsed_model.njnt == len(moving)
        finally:
            check_path.unlink()
        assert list(backend.robot_info.joint_names) == list(robot.robot_model.joints)
        assert list(backend._observation.robot_state.joint_names) == list(backend.robot_info.joint_names)
        assert all(name in moving for name in backend.robot_info.joint_names)
        libero_repo = Path(__file__).resolve().parents[2] / 'LIBERO'
        commit = subprocess.check_output(['git', '-C', str(libero_repo), 'rev-parse', 'HEAD'], text=True).strip()
        report = dict(configurations_checked=33, max_body_transform_abs_error=max_body_error,
            max_camera_transform_abs_error=max_camera_error, links=len(serialized.findall('link')),
            movable_joints=len(moving), collision_geometries=len(serialized.findall('.//collision')),
            visual_geometries=len(serialized.findall('.//visual')), all_meshes_loaded_by='MuJoCo URDF parser', joint_names_and_order_match_sim_bridge=True,
            camera_names_match_sim_bridge=list(config.cameras) == [c['name'] for c in cameras])
        write_json(output / 'validation.json', report)
        write_json(output / 'provenance.json', dict(libero_commit=commit, robosuite_version=robosuite.__version__,
            mujoco_version=mujoco.__version__, source_format='MJCF; LIBERO does not ship an original URDF',
            urdf_description='Non-spherized arm and gripper export; mount links excluded; root pose supplied by observation/JSON',
            velocity_limits='URDF-required placeholders only: arm 1 rad/s, fingers 0.1 m/s; not supplied by source MJCF; replace before time parameterization',
            collision_semantics='Original collision meshes preserved; MuJoCo uses convex mesh contact and contact masks, which URDF cannot fully encode. No self-collision ignore matrix exported.',
            missing_upstream_mtl_files=missing_material_sidecars, asset_sha256=copied))
        print(json.dumps(report, indent=2))
    finally:
        backend.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', default='libero_spatial')
    parser.add_argument('--task-id', type=int, default=0)
    parser.add_argument('--init-state-id', type=int, default=0)
    parser.add_argument('--height', type=int, default=256)
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'libero_panda')
    args = parser.parse_args()
    export(LiberoConfig(suite=args.suite, task_id=args.task_id, init_state_id=args.init_state_id,
                        image_height=args.height, image_width=args.width), args.output.resolve(), args.seed)
