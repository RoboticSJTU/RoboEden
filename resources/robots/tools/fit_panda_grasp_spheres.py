"""Reproducibly fit inscribed Panda grasping links; keep the validated arm unchanged."""
import argparse
import json
from pathlib import Path
import numpy as np
import trimesh
from robot_spheres_mcp.containment import sphere_clearances, validate_inner
from robot_spheres_mcp.model import Model, save


def fit(model, baseline, margin):
    records = json.loads(json.dumps(baseline))
    for row in records:
        if not row['link'].startswith('gripper0_'):
            continue
        geometry, = [item for item in model.geometries if item['link'] == row['link']]
        mesh = geometry['mesh']
        if geometry['kind'] == 'box':
            center = mesh.bounds.mean(axis=0)
            radius = np.min(mesh.extents)/2 - margin
            centers = np.array([[center[0]+horizontal,center[1],center[2]+vertical]
                                for horizontal in (-.004,0,.004) for vertical in (-.004,0,.004)])
            row['spheres'] = np.c_[centers,np.full(len(centers),radius)].tolist()
            continue
        rng = np.random.default_rng(20261011)
        points = rng.uniform(*mesh.bounds,size=(18000,3))
        surface, faces = trimesh.sample.sample_surface(mesh,3000,seed=20261011)
        candidates = np.vstack([points,np.asarray(row['spheres'])[:,:3],
                                *[surface-mesh.face_normals[faces]*depth for depth in (.001,.002,.004,.008)]])
        radii = sphere_clearances(geometry,candidates)-margin
        valid = radii > .0002
        centers, radii = candidates[valid], radii[valid]
        chosen = []
        count = 40 if row['link'] == 'gripper0_right_gripper' else 28
        for _ in range(count):
            index = int(radii.argmax())
            chosen.append([*centers[index],radii[index]])
            keep = np.linalg.norm(centers-centers[index],axis=1) > .85*radii[index]
            centers, radii = centers[keep], radii[keep]
        row['spheres'] = np.asarray(chosen).tolist()
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    folder = Path(__file__).resolve().parents[1]/'libero_panda'
    model = Model(folder/'robot.urdf')
    baseline = json.loads(args.baseline.read_text())
    records = fit(model,baseline,.00001)
    links = [row['link'] for row in records if row['link'].startswith('gripper0_')]
    report = validate_inner(model,records,links,.00001)
    if not report['certified']:
        raise ValueError(report)
    args.output.mkdir(parents=True,exist_ok=True)
    save(args.output/'robot_seed.json',records)
    save(args.output/'gripper_seed.json',[row for row in records if row['link'] in links])
    save(args.output/'containment.json',report)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
