"""Structural and reconstruction checks for the authored four-branch rack."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]


class RackTests(unittest.TestCase):
    def test_retained_geometry(self):
        manifest = json.loads((ROOT/'manifest.json').read_text())
        meshes = [trimesh.load(ROOT/name, force='mesh') for name in manifest['collision_meshes']]
        visual = trimesh.load(ROOT/manifest['visual_mesh'], force='scene')
        self.assertEqual(manifest['peg_count'], 4)
        self.assertEqual(len(manifest['pegs']), 4)
        self.assertEqual(len(meshes), 54)
        self.assertEqual(len(visual.geometry), 7)
        self.assertTrue(all(m.is_watertight and m.is_convex and m.volume > 0 for m in meshes))
        bounds = trimesh.util.concatenate(meshes).bounds
        np.testing.assert_allclose(bounds[:, 2], [0, .280], atol=1e-7)
        base = meshes[0]
        np.testing.assert_allclose(base.extents[:2], [.130, .130], atol=1e-7)
        np.testing.assert_allclose(visual.bounds, bounds, atol=1e-7)
        for peg in manifest['pegs']:
            self.assertGreater(peg['direction'][2], 0)
            np.testing.assert_allclose(np.array(peg['tip_m'])-peg['start_m'],
                                       np.array(peg['direction'])*peg['length_m'])

    def test_cabinet_scene_uses_rack(self):
        scene = REPO / 'roboeden/simulation/scenes/cd001'
        config = json.loads((scene / 'config.json').read_text())
        rack = next(prop for prop in config['props'] if prop['name'] == 'cup_rack')
        self.assertEqual((scene / rack['manifest']).resolve(strict=True), ROOT / 'manifest.json')
        self.assertEqual(rack['body_type'], 'dynamic')
        self.assertEqual(rack['frame'], 'drawer_top')
        self.assertEqual(rack['xy_m'], [0, .018])

    def test_reproducible_build(self):
        spec = importlib.util.spec_from_file_location('wooden_rack_builder', ROOT/'build.py')
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        output_root = REPO/'runs'
        output_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='wooden-rack-test-', dir=output_root) as temp:
            builder.build(temp)
            generated = Path(temp)
            self.assertEqual((generated/'manifest.json').read_bytes(), (ROOT/'manifest.json').read_bytes())
            for path in generated.iterdir():
                self.assertEqual(path.read_bytes(), (ROOT/path.name).read_bytes(), path.name)


if __name__ == '__main__':
    unittest.main()
