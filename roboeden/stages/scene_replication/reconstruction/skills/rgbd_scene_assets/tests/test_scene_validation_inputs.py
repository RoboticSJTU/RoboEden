"""Evidence-camera errors must fail before actual rendering starts."""
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'functions/scripts'))
from validate_scene import check, check_inspection_camera


def test_custom_camera_needs_both_fields_but_is_optional():
    check_inspection_camera({})
    with pytest.raises(ValueError, match='inspection_target_world'):
        check_inspection_camera({'inspection_eye_world': [1, 0, 1]})


@pytest.mark.parametrize('eye', [[0, 0], [0, 0, float('nan')], [0, 0, 0]])
def test_invalid_inspection_camera(eye):
    with pytest.raises(ValueError):
        check_inspection_camera({'inspection_target_world': [0, 0, 0], 'inspection_eye_world': eye})


def test_valid_inspection_camera():
    check_inspection_camera({'inspection_target_world': [0, 0, 1], 'inspection_eye_world': [0, -.5, 0]})


def test_reference_preview_count_is_bounded_and_explicit_views_are_reused():
    from validate_scene import preview_frames
    frames=[{'frame_index':i} for i in range(100)]
    assert preview_frames(frames)==[frames[0],frames[-1]]
    assert preview_frames(frames,[4,4,8])==[frames[4],frames[8]]
    assert preview_frames([])==[]
    with pytest.raises(ValueError):preview_frames(frames,limit=0)


def test_preview_run_renders_without_simulation_and_preserves_initial_joints(tmp_path, monkeypatch):
    """Exercise the orchestration with a renderer double, without GPU or inference."""
    import json
    from types import SimpleNamespace
    import numpy as np
    import roboeden_sapien
    import validate_scene

    class Art:
        def __init__(self): self.q=np.array([0.])
        def get_qpos(self): return self.q
        def set_qpos(self,q): self.q=np.array(q)
        def get_qlimits(self): return np.array([[0.,.2]])
        def get_links(self): return []
        def get_active_joints(self):
            return [SimpleNamespace(name='slide',set_friction=lambda value:None)]
    art=Art()
    actor=SimpleNamespace(per_scene_id=1,find_component_by_type=lambda _:SimpleNamespace(get_collision_shapes=lambda:[]))
    captures=[]
    class Scene:
        def __init__(self,*args):
            self.native=SimpleNamespace(set_ambient_light=lambda *a:None,add_directional_light=lambda *a,**kw:None)
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def add_object(self,*args): return actor
        def load_articulation(self,*args): return art
        def add_camera(self,*args): return SimpleNamespace(entity=SimpleNamespace(set_pose=lambda *a:None))
        def capture_observation(self,names,**kwargs):
            captures.append((names,kwargs))
            return {name:SimpleNamespace(rgb=np.zeros((8,8,3),np.uint8)) for name in names}
        def get_scene_definition(self):
            return SimpleNamespace(model_dump=lambda **kw:dict(initial_joints=art.q.tolist()))
        def get_scene_state(self): return dict(joints=art.q.tolist())
        def step_simulation(self,*args): pytest.fail('Preview must not advance simulation')
        def set_joint_targets(self,*args): pytest.fail('Preview must not drive joints')
    monkeypatch.setattr(roboeden_sapien,'Scene',Scene)
    monkeypatch.setattr(validate_scene,'check',lambda _:[])
    monkeypatch.setattr(validate_scene.cv2,'VideoCapture',lambda _:SimpleNamespace(
        set=lambda *a:None,read=lambda:(True,np.zeros((8,8,3),np.uint8)),release=lambda:None))
    K=[[10,0,4],[0,10,4],[0,0,1]]
    frames=[dict(frame_index=i,reliable=True,T_world_camera=np.eye(4).tolist()) for i in range(8)]
    paths={}
    data=dict(poses=dict(K_integer_center=K,frames=frames,world_frame='recorded'),
              observations=dict(K_integer_center=K,frames=frames,table_plane_world=dict(
                  normal=[0,0,1],basis_u_world=[1,0,0],basis_v_world=[0,1,0],
                  observed_uv_bounds_m=[[-1,-1],[1,1]],origin_world_m=[0,0,0])),
              depth_manifest=dict(width=8,height=8))
    for key,value in data.items():
        paths[key]=str(tmp_path/(key+'.json'));Path(paths[key]).write_text(json.dumps(value))
    urdf=tmp_path/'model.urdf';urdf.write_text('<robot name="fixture"><link name="root"/></robot>')
    spec=dict(paths,phase='final',video='unused',objects=[],articulations=[dict(name='cabinet',
              urdf_path=str(urdf),T_world_root=np.eye(4).tolist(),initial_joints={'slide':0.},
              drive_stiffness=10,drive_damping=.2,joint_friction=0)],table_thickness_estimate_m=.02,
              inspection_eye_world=[1,1,1],inspection_target_world=[0,0,.1])
    validate_scene.run(spec,{'validation':{'preview_views':2}},tmp_path)
    report=json.loads((tmp_path/'validation.json').read_text())
    assert set(report['tests'])=={'load'}
    assert len(report['previews'])==3
    assert len(captures)==4  # Two reference comparisons, overview and open arrangement.
    assert all(not options.get('include_segmentation') for _,options in captures)
    assert report['previews'][-1]['qpos']==pytest.approx([.2])
    assert art.q.tolist()==[0.]
    assert json.loads((tmp_path/'scene_definition.json').read_text())['initial_joints']==[0.]
    assert not list(tmp_path.rglob('*.mp4'))


def test_partial_registration_but_complete_final_inventory(tmp_path):
    import json
    import numpy as np
    import replication_runtime as runtime
    src=tmp_path/'placeholder'
    src.write_bytes(b'fixture')
    inventory=tmp_path/'inventory.json'
    inventory.write_text(json.dumps(dict(objects=[dict(id='ready'),dict(id='pending')])))
    selection=tmp_path/'selection.json'
    choices=dict(inventory_path='inventory.json',inventory_sha256=runtime.sha(inventory),objects={'ready':{},'pending':{}})
    selection.write_text(json.dumps(choices))
    spec=dict.fromkeys(('video','poses','observations','depth_manifest'),str(src))
    spec.update(phase='registration',image_selection=str(selection),objects=[dict(name='ready',visual_mesh=str(src),
                xyz_scale=[1]*3,T_world_model_rigid=np.eye(4).tolist(),collision_meshes=[str(src)])])
    assert check(spec)
    spec['phase']='final'
    with pytest.raises(ValueError,match='Assembly/selection mismatch'):check(spec)
    del choices['objects']['pending']
    selection.write_text(json.dumps(choices))
    with pytest.raises(ValueError,match='reviewed inventory'):check(spec)
