"""A contact region constrains candidates without deleting payload geometry."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest
import numpy as np
from action_skills.contracts import TargetRequest
from action_skills.manipulation.grasp_with_vertical_lift import grasp_with_vertical_lift


@dataclass
class Configuration:
    configuration: object


@dataclass
class Snapshot:
    configuration: object
    joints: object
    images: object
    observation_id: str = 'test:7'


class ContactHintsTest(unittest.TestCase):
    def test_planner_receives_full_points_and_restricted_masks(self):
        frame=SimpleNamespace(depth=np.ones((4,4)),K=np.eye(3),T_world_camera=np.eye(4),pixel_center_offset=0.)
        full_mask=np.ones((4,4),bool)
        full_points=np.arange(30,dtype=float).reshape(10,3)
        state=np.zeros(9)
        snapshot=Snapshot(Configuration(state),state,{'external':frame})
        robot=SimpleNamespace(joint_names=[],get_parameters=lambda:{'gripper_joint_names':[]},
            motion_planning=SimpleNamespace(validate_observed_motion=lambda *a,**k:True))
        environment=SimpleNamespace(context=object())
        with TemporaryDirectory() as temporary:
            config=Path(temporary)/'config.toml'
            config.write_text('[grasping]\napproach_m=0.1\n[motion_planning]\npoint_radius_m=0.002\n')
            controller=SimpleNamespace(memory=SimpleNamespace(forget_held=Mock()),
                set_phase=Mock(),acquire_target=lambda r:(snapshot,{'external':full_mask},full_points,environment,None),
                robot=robot,config_path=config,motion_settings={'track_spacing_m':.01},
                settings=SimpleNamespace(lift_m=.12,model_dump=lambda **k:{}),generator=object(),
                timing=object(),diagnostic_directory=None,debug=False,log=SimpleNamespace(record=Mock()))
            request=TargetRequest(target_prompt='mug',target_hints=[{'camera_id':'external','bbox_xyxy':[0.,0.,1.,1.]}],contact_hints=[{'camera_id':'external','bbox_xyxy':[0.,0.,.5,1.]}])
            module='action_skills.manipulation.grasp_with_vertical_lift'
            with patch(module+'.plan_grasp',return_value=(None,{})) as planner:
                result=grasp_with_vertical_lift(controller,request)
            args=planner.call_args
            self.assertIs(args.kwargs['object_points'],full_points)
            self.assertIs(args.kwargs['environment'],environment)
            self.assertGreater(args.args[3]['external'].sum(),0)
            self.assertLess(args.args[3]['external'].sum(),full_mask.sum())
            self.assertEqual(full_mask.sum(),16)
            self.assertEqual(result['status'],'not_executed')
