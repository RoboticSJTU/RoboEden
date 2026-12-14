"""Generate observation-filter reserves offline from published sphere audits.

Runtime consumers read robot_config.json; they never recalculate coverage gaps.
"""
import argparse
import copy
import json
import math
from pathlib import Path

from .model import digest, save

QUANTIZATION_M = 0.0005
MAX_EXTRA_M = 0.015


def model_reserve(directory, expected_spheres_sha256):
    directory = Path(directory)
    if digest(directory / 'spheres.json') != expected_spheres_sha256:
        raise ValueError('Observation coverage audit does not match published spheres')
    quality = json.loads((directory / 'quality.json').read_text())
    records = json.loads((directory / 'spheres.json').read_text())
    links = {r['link'] for r in records}
    inner = set(quality['summary'].get('inner_links', []))
    if not inner <= links:
        raise ValueError('Incomplete published observation shell')
    gaps = {name: 0.0 for name in links}
    seen = set()
    for row in quality['links']:
        name = row['link']
        if name not in inner:
            continue
        value = float(row['max_exposed_gap_m'])
        if not math.isfinite(value) or value < 0:
            raise ValueError('Invalid sampled observation gap')
        gaps[name] = max(gaps[name], value)
        seen.add(name)
    if seen != inner:
        raise ValueError('Missing inner-link observation audit')
    margins = {name: math.ceil(gap / QUANTIZATION_M) * QUANTIZATION_M
               for name, gap in sorted(gaps.items())}
    if any(value > MAX_EXTRA_M for value in margins.values()):
        raise ValueError('Published self-filter gap exceeds bounded inflation (15 mm)')
    return dict(extra_margin_m=max(margins.values(), default=0.0),
                link_extra_margin_m=margins, inner_links=sorted(inner),
                spheres_sha256=expected_spheres_sha256,
                quality_sha256=digest(directory / 'quality.json'))


def with_reserve(profile, stem, reserve):
    result = copy.deepcopy(profile)
    models = result.get('pointcloud_self_filter', {}).get('models', {}).copy()
    models[stem] = reserve
    result['pointcloud_self_filter'] = dict(
        schema_version=1,
        global_extra_margin_m=max(r['extra_margin_m'] for r in models.values()),
        quantization_m=QUANTIZATION_M, max_extra_margin_m=MAX_EXTRA_M,
        models=models,
        scope='Uniform observation self-filter expansion, added to caller base margin. '
              'Maximum across all links of all published robot/gripper models. '
              'Sampled coverage reserve; does not change collision radii or certify continuous coverage.')
    return result


def refresh_profile(folder, *, check=False):
    """Backfill/verify a profile using durable snapshots, without regenerating geometry."""
    folder = Path(folder).resolve()
    path = folder / 'robot_config.json'
    original = json.loads(path.read_text())
    result = copy.deepcopy(original)
    result.pop('pointcloud_self_filter', None)
    for stem in original['models']:
        manifest = folder / f'{stem}_vamp.json'
        if not manifest.exists():
            continue
        metadata = json.loads(manifest.read_text())
        if digest(folder / f'{stem}_spheres.json') != metadata['spheres_sha256']:
            raise ValueError('Published spheres changed; regenerate/re-publish the model')
        reserve = model_reserve(folder / f'{stem}_vamp_build/model', metadata['spheres_sha256'])
        result = with_reserve(result, stem, reserve)
    if 'pointcloud_self_filter' not in result:
        raise ValueError('No published model audits to generate self-filter configuration')
    if check:
        if original.get('pointcloud_self_filter') != result['pointcloud_self_filter']:
            raise ValueError('Stale/missing pointcloud_self_filter; run robot_spheres_mcp.self_filter')
    else:
        save(path, result)
    return result['pointcloud_self_filter']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    print(json.dumps(refresh_profile(args.folder, check=args.check), indent=2))


if __name__ == '__main__':
    main()
