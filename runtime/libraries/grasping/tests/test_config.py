"""Live configuration applies on both public paths without replacing a model."""
import numpy as np
import pytest

from roboeden_grasping.generator import GraspGenerator
from roboeden_robot import RobotRegistry
from .test_generator import ROOT
from .test_topdown import top_box


@pytest.mark.parametrize('method', ['generate', 'rank'])
def test_each_call_reloads_radius_and_lift_settings(tmp_path, monkeypatch, method):
    config = tmp_path/'config.toml'
    original = (ROOT/'runtime/libraries/config.toml').read_text()
    config.write_text(original)
    generator = GraspGenerator(RobotRegistry(ROOT/'runtime/resources/robots').robot('fr3_real','gripper'), config_path=config)
    geometry, library = generator.geometry, generator.library
    image, mask = top_box()
    import roboeden_grasping.proposals as proposals
    seen = []

    def evaluate(current, *args, **kwargs):
        # Exercise the real GPU adjustment with an analytically known interval.
        from roboeden_grasping.pose_clearance import lift_poses
        o = current.options
        seen.append(lift_poses(np.eye(4,dtype=np.float32)[None], np.array([[0,0,0,.01]],np.float32),
            np.zeros((1,3),np.float32), np.array([0,0,1],np.float32), current.point_radius,
            o.clearance_m, o.max_local_lift_m, pose_chunk=o.local_lift_pose_chunk,
            point_chunk=o.local_lift_point_chunk, max_iterations=o.local_lift_max_iterations,
            epsilon=o.local_lift_epsilon_m)[1][0])
        return None

    monkeypatch.setattr(proposals, 'evaluate', evaluate)
    def call():
        kwargs = dict(image=image, mask=mask, support_plane=[0,0,1,0])
        if method == 'generate':
            return generator.generate(**kwargs, view_mode='top_down')
        return generator.rank(np.eye(4,dtype=np.float32)[None], **kwargs)

    call()
    changed = original.replace('point_radius_m = 0.002', 'point_radius_m = 0.004')
    changed = changed.replace('clearance_m = 0.0003', 'clearance_m = 0.0006')
    for key, old, new in [('local_lift_pose_chunk',64,3), ('local_lift_point_chunk',2048,7),
                          ('local_lift_max_iterations',64,11), ('local_lift_epsilon_m',0.00001,0.00002)]:
        # TOML spells the epsilon without scientific notation.
        changed = changed.replace(f'{key} = {old}', f'{key} = {new}') if key != 'local_lift_epsilon_m' else changed.replace('local_lift_epsilon_m = 0.00001', f'{key} = {new}')
    config.write_text(changed)
    call()
    np.testing.assert_allclose(seen, [.01231, .01462], atol=1e-7)
    assert generator.geometry is geometry and generator.library is library
    assert generator.options.local_lift_pose_chunk == 3
    assert generator.options.local_lift_point_chunk == 7
    assert generator.options.local_lift_max_iterations == 11
    assert generator.point_radius == .004
    # A malformed edit fails the call instead of silently using cached values.
    config.write_text(changed.replace('local_lift_pose_chunk = 3', 'local_lift_pose_chunk = 0'))
    with pytest.raises(ValueError, match='positive integer'):
        call()
    assert len(seen) == 2


def test_configuration_requires_fields_and_records_effective_snapshot(tmp_path):
    config = tmp_path/'config.toml'
    original = (ROOT/'runtime/libraries/config.toml').read_text()
    config.write_text(original)
    gen = GraspGenerator(RobotRegistry(ROOT/'runtime/resources/robots').robot('fr3_real','gripper'), config_path=config)
    gen.generate(np.empty((0,3)))
    snapshot = gen.diagnostics['configuration']
    config.write_text(original.replace('point_radius_m = 0.002', 'point_radius_m = 0.003'))
    gen.generate(np.empty((0,3)))
    assert snapshot['motion_planning']['point_radius_m'] == .002
    assert gen.diagnostics['configuration']['motion_planning']['point_radius_m'] == .003
    config.write_text(original.replace('max_local_lift_m = 0.03\n',''))
    with pytest.raises(ValueError, match='documented fields'):
        gen.generate(np.empty((0,3)))
