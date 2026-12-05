"""URDF geometry/kinematics; no simulator and no robot-specific names."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
from .paths import local_path


def save(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def vector(text, count=3):
    values = np.fromstring(text, sep=' ')
    if values.shape != (count,) or not np.isfinite(values).all():
        raise ValueError(f'Expected {count} finite values: {text}')
    return values


def origin(element):
    t = np.eye(4)
    if element is not None:
        t[:3, 3] = vector(element.get('xyz', '0 0 0'))
        t[:3, :3] = Rotation.from_euler('xyz', vector(element.get('rpy', '0 0 0'))).as_matrix()
    return t


class Model:
    def __init__(self, urdf, package_map=None):
        self.path = Path(urdf).expanduser()
        if not self.path.is_absolute() or not self.path.is_file():
            raise ValueError('urdf must be an existing absolute file path (expand xacro first)')
        self.path = self.path.resolve()
        self.package_map = package_map or {}
        self.tree = ET.parse(self.path)
        self.xml = self.tree.getroot()
        if self.xml.tag != 'robot':
            raise ValueError('Input must be an expanded URDF robot')
        self.links = [e.get('name') for e in self.xml.findall('link')]
        if not self.links or None in self.links or len(set(self.links)) != len(self.links):
            raise ValueError('Missing/duplicate link names')
        self.joints = []
        children = set()
        for e in self.xml.findall('joint'):
            p, c = e.find('parent').get('link'), e.find('child').get('link')
            if p not in self.links or c not in self.links or c in children:
                raise ValueError('Invalid parent/child or multiple parents')
            children.add(c)
            kind = e.get('type')
            j = dict(name=e.get('name'), type=kind, parent=p, child=c, transform=origin(e.find('origin')))
            if kind != 'fixed':
                axis = e.find('axis')
                a = vector(axis.get('xyz', '1 0 0') if axis is not None else '1 0 0')
                if np.linalg.norm(a) == 0:
                    raise ValueError('Zero joint axis')
                j['axis'] = a / np.linalg.norm(a)
                lim = e.find('limit')
                j['lower'] = float(lim.get('lower')) if lim is not None and lim.get('lower') is not None else None
                j['upper'] = float(lim.get('upper')) if lim is not None and lim.get('upper') is not None else None
                mimic = e.find('mimic')
                j['mimic'] = dict(mimic.attrib) if mimic is not None else None
            self.joints.append(j)
        names = [j['name'] for j in self.joints]
        if None in names or len(names) != len(set(names)):
            raise ValueError('Missing/duplicate joint names')
        roots = set(self.links) - children
        if len(roots) != 1:
            raise ValueError('URDF must be one rooted tree')
        self.root = roots.pop()
        remaining = self.joints.copy(); self.ordered = []; seen = {self.root}
        while remaining:
            ready = [j for j in remaining if j['parent'] in seen]
            if not ready:
                raise ValueError('Disconnected/cyclic joint graph')
            for j in ready:
                if j['child'] in seen: raise ValueError('Cyclic joint graph')
                seen.add(j['child']); self.ordered.append(j); remaining.remove(j)
        if seen != set(self.links): raise ValueError('Disconnected links')
        self.active = [j for j in self.joints if j['type'] != 'fixed']
        self.geometries = []
        self.assets = {}
        for link in self.xml.findall('link'):
            for index, collision in enumerate(link.findall('collision')):
                geo = collision.find('geometry')
                if geo is None or len(geo) != 1: raise ValueError('Invalid collision geometry')
                shape = geo[0]; kind = shape.tag; t = origin(collision.find('origin'))
                primitive = None
                if kind == 'mesh':
                    file = self.resolve(shape.get('filename'))
                    loaded = trimesh.load(file, force='scene')
                    mesh = loaded.to_mesh() if isinstance(loaded, trimesh.Scene) else loaded
                    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces): raise ValueError(f'Empty mesh: {file}')
                    scale = vector(shape.get('scale', '1 1 1'))
                    if np.any(scale == 0): raise ValueError('Zero mesh scale')
                    mesh.apply_scale(scale)
                elif kind == 'box':
                    size = vector(shape.get('size'))
                    if np.any(size <= 0): raise ValueError('Nonpositive box size')
                    mesh = trimesh.creation.box(size)
                elif kind == 'cylinder':
                    radius, length = float(shape.get('radius')), float(shape.get('length'))
                    if min(radius, length) <= 0: raise ValueError('Nonpositive cylinder')
                    # Circumscribed polygon, not an inscribed mesh that silently loses material.
                    mesh = trimesh.creation.cylinder(radius/np.cos(np.pi/64), length, sections=64)
                elif kind == 'sphere':
                    radius = float(shape.get('radius'))
                    if radius <= 0: raise ValueError('Nonpositive sphere')
                    mesh = trimesh.creation.icosphere(subdivisions=3, radius=1)
                    inradius = np.min(np.einsum('ij,ij->i', mesh.triangles_center, mesh.face_normals))
                    mesh.apply_scale(radius/inradius)
                    primitive = np.r_[t[:3, 3], radius].tolist()
                else:
                    raise ValueError(f'Unsupported collision geometry {kind}')
                mesh.apply_transform(t); mesh.fix_normals()
                if not np.isfinite(mesh.vertices).all(): raise ValueError('Nonfinite mesh')
                self.geometries.append(dict(link=link.get('name'), index=index, kind=kind, mesh=mesh, analytic_sphere=primitive))
        if not self.geometries: raise ValueError('URDF has no collision geometry; visual meshes are not substituted')

    def resolve(self, uri):
        if not uri: raise ValueError('Missing mesh filename')
        if uri.startswith('package://'):
            package, _, suffix = uri[10:].partition('/')
            if package not in self.package_map: raise ValueError(f'Provide package_map[{package!r}] for {uri}')
            base = Path(self.package_map[package]).expanduser().resolve(); path = (base/suffix).resolve()
            if not path.is_relative_to(base): raise ValueError('Package URI escapes package root')
        elif uri.startswith('file://'): path = Path(uri[7:]).expanduser().resolve()
        elif '://' in uri: raise ValueError(f'Unsupported remote mesh URI {uri}')
        else: path = (self.path.parent/uri).resolve()
        path = local_path(path, self.path).resolve()
        if not path.is_file(): raise ValueError(f'Missing mesh {path}')
        self.assets[str(path)] = digest(path)
        return path

    def metadata(self):
        return dict(robot=self.xml.get('name'), root_link=self.root, links=self.links,
                    joints=[{k:v for k,v in j.items() if k not in ('transform','axis')} for j in self.joints],
                    urdf_joint_order=[j['name'] for j in self.active],
                    collision=[dict(link=g['link'],index=g['index'],kind=g['kind'],triangles=len(g['mesh'].faces),watertight=bool(g['mesh'].is_watertight)) for g in self.geometries],
                    links_without_collision=sorted(set(self.links)-{g['link'] for g in self.geometries}),
                    urdf_sha256=digest(self.path), assets=self.assets,
                    primitive_reference='Boxes exact; cylinders/spheres use conservative circumscribed meshes for mesh metrics. Sphere analytic containment handled separately.')

    def require_scalar_joints(self):
        from roboeden_robot.joint_coupling import JointCoupling
        self.coupling = JointCoupling(self.xml)
        if not self.coupling.independent_names:
            raise ValueError('VAMP requires at least one independent scalar joint')
        self.independent = [j for j in self.active if not j['mimic']]

    def fk(self, q):
        if any(j.get('mimic') for j in self.active):
            from roboeden_robot.joint_coupling import JointCoupling
            q = JointCoupling(self.xml).expand(q)
        ts = {self.root:np.eye(4)}
        for j in self.ordered:
            motion = np.eye(4)
            if j['type'] != 'fixed':
                value = q[j['name']]
                if j['type'] in ('revolute','continuous'): motion[:3,:3] = Rotation.from_rotvec(j['axis']*value).as_matrix()
                elif j['type'] == 'prismatic': motion[:3,3] = j['axis']*value
                else: raise ValueError(f'FK unsupported joint {j["type"]}')
            ts[j['child']] = ts[j['parent']]@j['transform']@motion
        return ts

    def rigid_frames(self):
        """group root and T_group_link, independent of all joint positions."""
        frames={self.root:(self.root,np.eye(4))}
        for j in self.ordered:
            group,t = frames[j['parent']]
            frames[j['child']] = (group,t@j['transform']) if j['type']=='fixed' else (j['child'],np.eye(4))
        return frames

    def write_spheres(self, records, path):
        tree = ET.ElementTree(ET.fromstring(ET.tostring(self.xml)))
        for e in tree.findall('.//mesh'):
            e.set('filename',str(self.resolve(e.get('filename'))))
        bylink={r['link']:r['spheres'] for r in records}
        for link in tree.findall('link'):
            for e in list(link.findall('collision')): link.remove(e)
            for i,s in enumerate(bylink.get(link.get('name'),[])):
                c=ET.SubElement(link,'collision',name=f'sphere_{i}')
                ET.SubElement(c,'origin',xyz=' '.join(map(str,s[:3])),rpy='0 0 0')
                ET.SubElement(ET.SubElement(c,'geometry'),'sphere',radius=str(s[3]))
        ET.indent(tree);tree.write(path,encoding='utf-8',xml_declaration=True)


def validate_spheres(model, records):
    expected={g['link'] for g in model.geometries};seen=set()
    for r in records:
        name=r['link']; s=np.asarray(r['spheres'],dtype=float)
        if name not in expected or name in seen or s.ndim!=2 or s.shape[1]!=4 or not len(s) or len(s)>4096 or not np.isfinite(s).all() or np.any(s[:,3]<=0):
            raise ValueError(f'Invalid/duplicate/empty spheres for {name}; expected finite positive [x,y,z,r]')
        seen.add(name)
    if seen!=expected: raise ValueError(f'Missing collision links: {expected-seen}')


def sphere_gap(points,spheres):
    s=np.asarray(spheres); result=[]
    for start in range(0,len(points),512):
        result.append((np.linalg.norm(points[start:start+512,None,:]-s[None,:,:3],axis=2)-s[None,:,3]).min(1))
    return np.concatenate(result) if result else np.array([])


def group_spheres(model, records, target):
    frames=model.rigid_frames();group,t=frames[target];rows=[]
    for r in records:
        g,other=frames[r['link']]
        if g!=group:continue
        tr=np.linalg.inv(t)@other;s=np.array(r['spheres']);s[:,:3]=s[:,:3]@tr[:3,:3].T+tr[:3,3];rows.extend(s)
    return np.array(rows)
