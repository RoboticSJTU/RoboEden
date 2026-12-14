"""Actual CuACD GPU decomposition and PhysX cooking on new synthetic fixtures."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
import trimesh

from scene_assets_mcp.collision import generate_mesh_collisions
from scene_assets_mcp.jobs import save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    import sapien
    material = sapien.physx.PhysxMaterial(.7,.7,0)
    fixtures = dict(box=trimesh.creation.box(extents=[.03,.04,.05]),
                    annulus=trimesh.creation.annulus(r_min=.02,r_max=.03,height=.04,sections=32))
    rows = []
    for name, geometry in fixtures.items():
        source = output/(name+'.glb')
        geometry.export(source)
        result = generate_mesh_collisions(source,output/name)
        cooked = []
        for path in result['resolved_collision_meshes']:
            cooked.append(sapien.physx.PhysxCollisionShapeConvexMesh(path,np.ones(3),material))
        assert len(cooked) == result['piece_count'] > 0
        origin_inside = any(np.all(ConvexHull(x.vertices).equations[:,3] <= 1e-8) for x in cooked)
        assert origin_inside == (name=='box'), 'Synthetic annulus bore was filled'
        rows.append(dict(fixture=name,pieces=len(cooked),origin_inside_cooked_union=origin_inside,
                         receipt=name+'/generation.json'))
    report = dict(ok=True,backend='cuacd',profile='default',fixtures=rows,
        scope='Actual NVIDIA GPU generation and PhysX convex cooking of synthetic fixtures only; no existing assets changed or robot task tested.')
    save(output/'smoke.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
