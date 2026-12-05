"""Check local single-material OBJ references; derive missing MTLs from URDF RGBA.

Existing files are never overwritten. Generation is restricted to one library
and one material name per OBJ with an explicit, consistent URDF visual color.
"""
import argparse
import json
import math
from pathlib import Path
import shlex
import xml.etree.ElementTree as ET


def _directives(path, keyword):
    values = []
    for line in path.read_text().splitlines():
        head = line.split(maxsplit=1)
        if not head or head[0] != keyword:
            continue
        words = shlex.split(line, comments=True)
        if words and words[0] == keyword:
            values.extend(words[1:])
    return values


def material_plan(urdf):
    urdf = Path(urdf).resolve(strict=True)
    root = ET.parse(urdf).getroot()
    named = {m.get('name'): m.find('color') for m in root.findall('material')}
    plan = {}
    for visual in root.findall('./link/visual'):
        mesh = visual.find('./geometry/mesh')
        if mesh is None or Path(mesh.get('filename')).suffix.lower() != '.obj':
            continue
        path = (urdf.parent / mesh.get('filename')).resolve(strict=True)
        libraries = set(_directives(path, 'mtllib'))
        names = set(_directives(path, 'usemtl'))
        if not libraries and not names:
            continue
        if len(libraries) != 1 or len(names) != 1:
            raise ValueError(f'Cannot infer a multi-material OBJ: {path}')
        material = visual.find('material')
        color = material.find('color') if material is not None else None
        if color is None and material is not None:
            color = named.get(material.get('name'))
        if color is None:
            raise ValueError(f'Explicit URDF visual RGBA required: {path}')
        rgba = tuple(float(x) for x in color.get('rgba', '').split())
        if len(rgba) != 4 or not all(math.isfinite(x) and 0 <= x <= 1 for x in rgba):
            raise ValueError(f'Invalid URDF RGBA: {path}')
        target = (path.parent / next(iter(libraries))).resolve()
        if not target.is_relative_to(urdf.parent):
            raise ValueError(f'Material reference escapes robot profile: {target}')
        spec = {'name': next(iter(names)), 'rgba': rgba}
        if target in plan and plan[target] != spec:
            raise ValueError(f'Conflicting URDF colors for {target}')
        plan[target] = spec
    return plan


def check_or_create(urdf, *, write=False):
    plan = material_plan(urdf)  # Validate the whole plan before creating files.
    created, missing = [], []
    for path, spec in plan.items():
        if not path.is_file():
            if not write:
                missing.append(str(path))
                continue
            color = ' '.join(format(x, '.9g') for x in spec['rgba'][:3])
            text = ('# Derived from the explicit URDF visual RGBA; no texture map.\n'
                    f'newmtl {spec["name"]}\nKd {color}\nd {spec["rgba"][3]:.9g}\n')
            with path.open('x') as stream:
                stream.write(text)
            created.append(str(path))
        if spec['name'] not in _directives(path, 'newmtl'):
            raise ValueError(f'Material name not defined in {path}: {spec["name"]}')
    return {'checked_materials': len(plan), 'created': created, 'missing': missing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('urdf', type=Path)
    parser.add_argument('--write-missing', action='store_true', help='Create only missing sidecars; preserve existing files')
    args = parser.parse_args()
    result = check_or_create(args.urdf, write=args.write_missing)
    print(json.dumps(result, indent=2))
    raise SystemExit(bool(result['missing']))


if __name__ == '__main__':
    main()
