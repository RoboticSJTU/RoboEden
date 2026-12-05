#!/usr/bin/env python3
"""Read-only preflight for a portable fixed/prismatic/revolute object URDF.
Standard library only. A pass is not geometric, rendering or simulation validation.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def audit(path):
    path = Path(path).resolve()
    errors, resources, joint_rows = [], {}, []

    def numbers(text, count, label, positive=False):
        try:
            values = [float(x) for x in text.split()]
            if len(values) != count or not all(math.isfinite(x) for x in values):
                raise ValueError()
            if positive and not all(x > 0 for x in values):
                raise ValueError()
            return values
        except (ValueError, AttributeError):
            errors.append(f'{label}: expected {count} finite' + (' positive' if positive else '') + ' numbers')
            return None

    def resource(value):
        if not value or '://' in value or Path(value).is_absolute():
            errors.append(f'Nonportable resource: {value!r}')
            return
        target = (path.parent / value).resolve()
        if not target.is_relative_to(path.parent):
            errors.append(f'Resource escapes asset directory: {value!r}')
        elif not target.is_file():
            errors.append(f'Missing resource: {value!r}')
        else:
            resources[value] = hashlib.sha256(target.read_bytes()).hexdigest()

    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as exc:
        return {'status': 'failed', 'errors': [str(exc)], 'scope': 'static URDF preflight only'}
    if root.tag != 'robot':
        errors.append('Root element must be robot')
    links = root.findall('link')
    names = [link.get('name') for link in links]
    if not names or any(not name for name in names) or len(set(names)) != len(names):
        errors.append('Links must have unique nonempty names')
    known = set(names)
    parent_of, children, joint_names = {}, {}, set()
    movable = 0
    for j in root.findall('joint'):
        name, kind = j.get('name'), j.get('type')
        if not name or name in joint_names:
            errors.append('Joints must have unique nonempty names')
        joint_names.add(name)
        parent = j.find('parent'); child = j.find('child')
        pn = parent.get('link') if parent is not None else None
        cn = child.get('link') if child is not None else None
        if pn not in known or cn not in known or pn == cn:
            errors.append(f'{name}: invalid parent/child')
        if cn in parent_of:
            errors.append(f'{name}: child has multiple parents')
        parent_of[cn] = pn
        children.setdefault(pn, []).append(cn)
        row = {'name': name, 'type': kind, 'parent': pn, 'child': cn}
        if kind not in ('fixed', 'prismatic', 'revolute') or j.find('mimic') is not None:
            errors.append(f'{name}: unsupported joint type or coupling; requires a dedicated validator')
        elif kind != 'fixed':
            movable += 1
            axis = j.find('axis')
            values = numbers(axis.get('xyz', '1 0 0') if axis is not None else '1 0 0', 3, f'{name} axis')
            if values is not None and sum(v*v for v in values) == 0:
                errors.append(f'{name}: zero joint axis')
            row['axis'] = values
            limit = j.find('limit')
            if limit is None:
                errors.append(f'{name}: missing finite limit')
            else:
                lim = numbers(' '.join(limit.get(k, '') for k in ('lower', 'upper', 'effort', 'velocity')), 4, f'{name} limits')
                if lim is not None:
                    if not (lim[0] < lim[1] and lim[2] > 0 and lim[3] > 0):
                        errors.append(f'{name}: invalid range/effort/velocity')
                    row['limits'] = dict(zip(('lower', 'upper', 'effort', 'velocity'), lim))
            row['position_unit'] = 'm' if kind == 'prismatic' else 'rad'
        joint_rows.append(row)
    roots = known - set(parent_of)
    if len(roots) != 1:
        errors.append('Expected one root link')
    if len(roots) == 1:
        seen, stack = set(), list(roots)
        while stack:
            name = stack.pop()
            if name in seen:
                errors.append('Cycle or repeated child in link graph')
                continue
            seen.add(name); stack.extend(children.get(name, []))
        if seen != known:
            errors.append('Disconnected links or a disconnected cycle')
    if not movable:
        errors.append('No supported movable joint; this checker targets articulated objects')
    for link in links:
        name = link.get('name')
        # A truly empty fixed root anchor can omit physical geometry/inertia.
        anchor = name in roots and not any(link.find(k) is not None for k in ('visual', 'collision', 'inertial'))
        if anchor:
            continue
        for kind in ('visual', 'collision', 'inertial'):
            if link.find(kind) is None:
                errors.append(f'{name}: missing {kind}')
        inertial = link.find('inertial')
        if inertial is not None:
            mass = inertial.find('mass'); tensor = inertial.find('inertia')
            numbers(mass.get('value') if mass is not None else None, 1, f'{name} mass', True)
            vals = numbers(' '.join(tensor.get(k, '') for k in ('ixx', 'ixy', 'ixz', 'iyy', 'iyz', 'izz')) if tensor is not None else None, 6, f'{name} inertia')
            if vals is not None:
                a,b,c,d,e,f = vals
                if not (a > 0 and a*d-b*b > 0 and a*(d*f-e*e)-b*(b*f-c*e)+c*(b*e-c*d) > 0):
                    errors.append(f'{name}: inertia is not positive definite')
    for el in root.iter('origin'):
        numbers(el.get('xyz', '0 0 0'), 3, 'origin xyz')
        numbers(el.get('rpy', '0 0 0'), 3, 'origin rpy')
    for el in root.iter('mesh'):
        resource(el.get('filename'))
        numbers(el.get('scale', '1 1 1'), 3, 'mesh scale', True)
    for el in root.iter('texture'):
        resource(el.get('filename'))
    for geo in root.iter('geometry'):
        if len(geo) != 1:
            errors.append('geometry must contain one shape')
        for shape in geo:
            if shape.tag == 'box':
                numbers(shape.get('size'), 3, 'box size', True)
            elif shape.tag in ('sphere', 'cylinder'):
                numbers(shape.get('radius'), 1, 'shape radius', True)
                if shape.tag == 'cylinder':
                    numbers(shape.get('length'), 1, 'cylinder length', True)
            elif shape.tag != 'mesh':
                errors.append(f'Unsupported geometry: {shape.tag}')
    return {'status': 'failed' if errors else 'static_checks_passed', 'errors': errors,
            'urdf': str(path), 'urdf_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'root_links': sorted(str(n) for n in roots), 'link_count': len(links),
            'supported_movable_joints': movable, 'joints': joint_rows, 'resource_sha256': resources,
            'scope': 'Static XML, topology, basic inertial and portable resource checks only. Mesh contents, physical plausibility, texture dependencies inside meshes, visual quality, cavity, clearance and motion are not tested.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('urdf', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    result = audit(args.urdf)
    text = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end='')
    return 0 if result['status'] == 'static_checks_passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
