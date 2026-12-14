"""Coordinate direction, dependency closure, provenance and non-overwrite contracts."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scene_assets_mcp.agent_bundle import (
    _binding, _hash, _read, _write, _Resources, normalize_render_settings, prepare_agent_bundle,
)


@pytest.fixture
def reconstruction(tmp_path,monkeypatch):
    from roboeden_sapien import SceneDefinition
    from roboeden_robot import Robot
    import roboeden_runtime.configuration as configuration
    run=tmp_path/'run'; source=run/'delivery/runtime'; source.mkdir(parents=True)
    inputs=tmp_path/'inputs';inputs.mkdir();recording=tmp_path/'recording';recording.mkdir()
    world_base=np.eye(4);world_base[:3,3]=[2,3,4]
    world_camera=np.eye(4);world_camera[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]];world_camera[:3,3]=[5,7,9]
    _write(recording/'frames.json',[dict(frame_id=0,robot_base_link="fixture_base",T_world_root=world_base.tolist(),T_world_camera={'wrist':world_camera.tolist()})])
    _write(inputs/'camera_poses.json',dict(T_recording_world_camera0=world_camera.tolist(),frames=[dict(frame_index=0,T_world_camera=np.eye(4).tolist())]))
    _write(inputs/'recording_provenance.json',dict(recording_directory=str(recording),source_sha256={'frames.json':_hash(recording/'frames.json')}))
    # Public recording closure required by the reconstruction delivery contract.
    frames=_read(recording/'frames.json')
    frames[0].update(joints=[0.0,0.04],time_s=0.0,video_time_s=0.0,step_index=0,
        rgb_paths={'wrist':'rgb/0.png'},depth_paths={'wrist':'depth/0.npz'})
    _write(recording/'frames.json',frames)
    (recording/'rgb').mkdir();(recording/'rgb/0.png').write_bytes(b'rgb fixture')
    (recording/'depth').mkdir();np.savez(recording/'depth/0.npz',depth=np.ones((2,2)))
    _write(recording/'camera_calibrations.json',{'wrist':{'K':np.eye(3).tolist(),'width':2,'height':2}})
    for name in ('calibration.json','recording.json','rgbd_manifest.json','depth_manifest.json'):
        _write(recording/name,{})
    _write(recording/'segments.json',{'segments':[{'start_frame':0,'end_frame_exclusive':1}]})
    (recording/'scene_rgb.mp4').write_bytes(b'video fixture')
    # Runtime and capture selectors deliberately differ. The full URDF is read
    # independently of any native model or configured execution environment.
    package = recording/'deployment/robots/fixture'
    _write(package/'robot_config.json',dict(robot_id='fixture', root_link='fixture_base', source_urdf='robot.urdf'))
    (package/'robot.urdf').write_text("""<robot name="fixture"><link name="fixture_base"/>
      <link name="hand"/><link name="tip"/>
      <joint name="arm" type="revolute"><parent link="fixture_base"/><child link="hand"/>
      <axis xyz="0 0 1"/><limit lower="-3" upper="3" effort="1" velocity="1"/></joint>
      <joint name="finger" type="prismatic"><parent link="hand"/><child link="tip"/>
      <axis xyz="1 0 0"/><limit lower="0" upper=".1" effort="1" velocity="1"/></joint></robot>""")
    _write(package/'robot_vamp.json', {'joint_order': {'kernel_joint_order':['arm','finger']}})
    intr=dict(K=np.eye(3).tolist(),width=2,height=2,pixel_center_offset=.5)
    _write(recording/'calibration.json',dict(intr,camera_name='wrist'))
    _write(recording/'camera_calibrations.json',{'wrist':intr})
    mount = (np.linalg.inv(world_base) @ world_camera).tolist()
    rig=dict(schema_version=2,robot='fixture',base_link='fixture_base',gripper_joint_names=['finger'],
        initial_robot_base_pose_world=world_base.tolist(), cameras=[dict(name='wrist',parent_link='hand',
        intrinsics=dict(intr,model='pinhole'),extrinsics={'T_parent_camera':mount})])
    _write(package/'measured.json',rig)
    _write(recording/'deployment/robot_cameras.json',rig)
    sel = dict(selection='robots/fixture/robot_config.json',camera_config='measured.json')
    _write(recording/'deployment/deployment.json',dict(robot=sel,camera_calibration='robot_cameras.json'))
    (recording/'deployment/robot.toml').write_text('[robot]\n'+''.join(f'{k} = "{v}"\n' for k,v in sel.items()))
    _write(recording/'private_source_scene.json',{'forbidden':'source object truth'})
    _write(inputs/'recording_provenance.json',dict(recording_directory=str(recording),source_sha256={
        name:_hash(recording/name) for name in ('frames.json','scene_rgb.mp4','segments.json','calibration.json')}))
    run_doc=dict(run_id='fixture',mode='recorded_rgbd',input_directory=str(inputs),input_sha256={str(p):_hash(p) for p in inputs.iterdir()})
    _write(run/'run.json',run_doc)
    table_pose=np.eye(4);table_pose[:3,3]=[1,2,3]
    definition=SceneDefinition.model_validate(dict(config=dict(ground=False),objects=[dict(name='observed_table',shape='box',body_type='static',half_size=[.4,.3,.01],T_world_object=table_pose.tolist())])).model_dump(mode='json')
    doc=dict(schema='roboeden-relative-scene-v1',world_frame='First recorded OpenCV camera: X right, Y down, Z forward; metres',definition=definition,
             shape_estimates={'observed_table':{}},render_settings={'direction':[1,0,0], 'ambient':[.6]*3},quality_accepted=False,limitations=['fixture estimate'],validation_config={'old_threshold':99})
    _write(source/'scene.json',doc);_write(source/'assets.json',dict(objects=[]))
    (source/'previews').mkdir();(source/'previews/scene.jpg').write_bytes(b'preview fixture')
    (source/'load_scene.py').write_text('raise RuntimeError("Do not execute")')
    _write(source/'sha256.json',{str(p.relative_to(source)):_hash(p) for p in source.rglob('*') if p.is_file()})
    _write(run/'delivery/delivery_manifest.json',dict(run_id='fixture',approved_for_delivery=True,runtime_directory=str(source),runtime_sha256_manifest=_hash(source/'sha256.json')))
    config=tmp_path/'runtime.toml';config.write_text('fixture=true')
    monkeypatch.setattr(configuration,'load_robot_configuration',lambda path: SimpleNamespace(path=config,robot_configs=tmp_path,robot_id='fixture',camera_config='camera.json'))
    monkeypatch.setattr(Robot,'load_parameters',lambda *a,**k:dict(root_link='fixture_base',configuration_fingerprint='fixture',initial_robot_base_pose_world=world_base.tolist(),cameras={'wrist':{'depth_range_m':[.2,3.]}}))
    return run,source,config,run_doc,doc


def test_full_export_uses_base_inverse_and_preserves_local_geometry(reconstruction,tmp_path):
    run,source,config,_,doc=reconstruction
    out=tmp_path/'prepared'
    before={str(p):_hash(p) for p in run.rglob('*') if p.is_file()}
    result=prepare_agent_bundle(str(run),str(out),str(config))
    scene=_read(out/'scene.json')
    # world point = R*[1,2,3]+[5,7,9] = [3,8,12], then subtract base [2,3,4].
    np.testing.assert_allclose(np.array(scene['definition']['objects'][0]['T_world_object'])[:3,3],[1,5,8])
    assert scene['definition']['objects'][0]['half_size']==doc['definition']['objects'][0]['half_size']
    assert 'quality_accepted' not in scene and 'limitations' not in scene
    manifest=_read(out/'bundle.json');assert 'source' not in manifest and 'limitations' not in manifest
    assert not (out/'alignment.json').exists()
    parameters=_read(out/'model_parameters.json');assert 'uncertainty' not in parameters
    assert scene['world_frame']=='robot_base' and 'validation_config' not in scene
    assert scene['render_settings']=={'ambient':[.6]*3,'color':[2]*3,'direction':[0,1,0]}
    assert not (out/'load_scene.py').exists() and not (out/'previews').exists()
    assert (out/'furnitures/observed_table/preview.jpg').exists()
    assert result['campaign_started'] is False
    assert manifest['recording']=='recording/manifest.json'
    assert not (out/'recording/private_source_scene.json').exists()
    readme=(out/'README.md').read_text()
    assert readme.startswith('# Skill Development Assets\n') and readme.isascii()
    assert 'management-side information, not localization answers' in readme
    assert before=={str(p):_hash(p) for p in run.rglob('*') if p.is_file()}
    for name,value in _read(out/'sha256.json').items():
        assert _hash(out/name)==value
    with pytest.raises(FileExistsError): prepare_agent_bundle(str(run),str(out),str(config))


def test_exported_legacy_lighting_applies_in_scene_host(reconstruction, tmp_path):
    from roboeden_runtime.hosting.scene import setup

    run, _, config, _, _ = reconstruction
    out = tmp_path/'lighting'
    prepare_agent_bundle(str(run), str(out), str(config))
    runtime = SimpleNamespace(path=config, robot_configs=tmp_path, robot_id='fixture', camera_config='camera.json')
    _, configure_scene, _ = setup(out, runtime)
    actor = Mock()
    actor.find_component_by_type.return_value.get_collision_shapes.return_value = []
    native = Mock()
    native.render_system.lights = ['native-light']
    configure_scene(SimpleNamespace(_actors={'observed_table': actor}, _robots={}, native=native), None)
    native.remove_light.assert_called_once_with('native-light')
    native.set_ambient_light.assert_called_once_with([.6]*3)
    native.add_directional_light.assert_called_once_with([0,1,0], [2]*3, shadow=False)


def test_lighting_preserves_explicit_color_and_fills_missing_ambient():
    lighting = {'direction':[1,2,3], 'color':[.1,0,1.5]}
    assert normalize_render_settings(lighting) == {**lighting, 'ambient':[.4]*3}
    assert 'ambient' not in lighting
    assert normalize_render_settings({}) == {}


@pytest.mark.parametrize(('settings', 'field'), [
    (None, 'render_settings'),
    ({'ambient':[.6]*3}, 'direction'),
    ({'direction':[0]*3}, 'direction'),
    ({'direction':[1,0,0], 'color':None}, 'color'),
    ({'direction':[1,0,0], 'color':[1,2]}, 'color'),
    ({'direction':[1,0,0], 'color':[1,True,2]}, 'color'),
    ({'direction':[1,0,0], 'ambient':[.6,-.6,.6]}, 'ambient'),
    ({'direction':[1,0,0], 'color':[1,2,float('inf')]}, 'color'),
])
def test_reject_invalid_render_settings(settings, field):
    with pytest.raises(ValueError, match=field):
        normalize_render_settings(settings)


def test_already_organized_preview_is_preserved(reconstruction,tmp_path):
    run,source,config,_,_=reconstruction
    relative='furnitures/observed_table/preview.jpg'
    preview=source/relative;preview.parent.mkdir(parents=True)
    preview.write_bytes(b'already organized preview')
    _write(source/'assets.json',dict(objects=[dict(name='observed_table',units='metre',scale_baked=True,preview=relative)]))
    _write(source/'sha256.json',{str(p.relative_to(source)):_hash(p) for p in source.rglob('*') if p.is_file() and p.name!='sha256.json'})
    delivery=_read(run/'delivery/delivery_manifest.json');delivery['runtime_sha256_manifest']=_hash(source/'sha256.json')
    _write(run/'delivery/delivery_manifest.json',delivery)
    out=tmp_path/'organized'
    prepare_agent_bundle(str(run),str(out),str(config))
    assert (out/relative).read_bytes()==preview.read_bytes()
    assert relative in _read(out/'sha256.json')
    assert _read(out/'assets.json')['objects'][0]['preview']==relative


def test_binding_rejects_wrong_camera_and_tampered_recording(reconstruction):
    run,_,_,run_doc,doc=reconstruction
    inputs=Path(run_doc['input_directory'])
    poses=_read(inputs/'camera_poses.json');poses['T_recording_world_camera0'][0][3]+=1
    _write(inputs/'camera_poses.json',poses)
    run_doc['input_sha256'][str(inputs/'camera_poses.json')]=_hash(inputs/'camera_poses.json')
    with pytest.raises(ValueError,match='uniquely match'): _binding(run_doc,doc)
    frames=Path(_read(inputs/'recording_provenance.json')['recording_directory'])/'frames.json'
    frames.write_text('[]')
    with pytest.raises(ValueError,match='frame hash'): _binding(run_doc,doc)


def test_missing_selected_delivery_no_partial_output(reconstruction,tmp_path):
    run,source,config,_,_=reconstruction
    (source/'previews/scene.jpg').write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash mismatch'): prepare_agent_bundle(str(run),str(tmp_path/'bad'),str(config))
    assert not (tmp_path/'bad').exists()


def test_urdf_texture_closure_and_escape(tmp_path):
    src=tmp_path/'src';dst=tmp_path/'dst';src.mkdir();dst.mkdir()
    (src/'model.urdf').write_text('<robot><link><visual><geometry><mesh filename="part.obj"/></geometry><material><texture filename="texture.png"/></material></visual></link></robot>')
    (src/'part.obj').write_text('mtllib material.mtl\nv 0 0 0\n')
    (src/'material.mtl').write_text('newmtl x\nmap_Kd texture.png\n')
    (src/'texture.png').write_bytes(b'fixture')
    copier=_Resources(src,dst,{p.name:_hash(p) for p in src.iterdir()})
    copier.copy('model.urdf')
    assert {p.name for p in dst.iterdir()}=={p.name for p in src.iterdir()}
    outside=tmp_path/'outside.obj';outside.write_text('v 0 0 0')
    with pytest.raises(ValueError,match='escapes'):copier.copy('../outside.obj')


def test_failed_copy_cleans_staging(reconstruction,tmp_path):
    run,source,config,_,_=reconstruction
    doc=_read(source/'scene.json');doc['definition']['objects'][0]['shape']='mesh';doc['definition']['objects'][0]['visual_mesh']='furnitures/observed_table/missing.glb'
    _write(source/'scene.json',doc)
    hashes=_read(source/'sha256.json');hashes['scene.json']=_hash(source/'scene.json');_write(source/'sha256.json',hashes)
    delivery=_read(run/'delivery/delivery_manifest.json');delivery['runtime_sha256_manifest']=_hash(source/'sha256.json');_write(run/'delivery/delivery_manifest.json',delivery)
    with pytest.raises(FileNotFoundError):prepare_agent_bundle(str(run),str(tmp_path/'failed'),str(config))
    assert not (tmp_path/'failed').exists() and not list(tmp_path.glob('.failed-*'))


def test_preview_also_used_as_mesh_texture_is_preserved(reconstruction,tmp_path):
    run,source,config,_,_=reconstruction
    doc=_read(source/'scene.json')
    obj=dict(doc['definition']['objects'][0]);obj.update(name='textured',shape='mesh',visual_mesh='objects/textured/mesh.obj',body_type='static')
    # Static mesh organization uses furnitures; keep that declared convention.
    obj['visual_mesh']='furnitures/textured/mesh.obj'
    doc['definition']['objects'].append(obj);doc['shape_estimates']['textured']={}
    folder=source/'furnitures/textured';folder.mkdir(parents=True)
    (folder/'mesh.obj').write_text('mtllib material.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
    (folder/'material.mtl').write_text('newmtl x\nmap_Kd ../../previews/scene.jpg\n')
    from PIL import Image
    Image.new('RGB',(2,2)).save(source/'previews/scene.jpg')
    _write(source/'assets.json',dict(objects=[dict(name='textured',units='metre',scale_baked=True,preview='previews/scene.jpg')]))
    _write(source/'scene.json',doc)
    _write(source/'sha256.json',{str(p.relative_to(source)):_hash(p) for p in source.rglob('*') if p.is_file() and p.name!='sha256.json'})
    delivery=_read(run/'delivery/delivery_manifest.json');delivery['runtime_sha256_manifest']=_hash(source/'sha256.json');_write(run/'delivery/delivery_manifest.json',delivery)
    out=tmp_path/'textured_output'
    prepare_agent_bundle(str(run),str(out),str(config))
    assert (out/'previews/scene.jpg').is_file()
    assert 'previews/scene.jpg' in _read(out/'sha256.json')


def test_configured_joint_damping_preserves_all_other_physics(reconstruction,tmp_path):
    run,source,config,_,_=reconstruction
    doc=_read(source/'scene.json')
    catalog=[]
    for name,kind,dynamics in [('drawer','prismatic','<dynamics friction=".15" damping="1.5"/>'),
                                ('door','revolute','')]:
        folder=source/'furnitures'/name;folder.mkdir(parents=True)
        (folder/'model.urdf').write_text(f'''<robot name="{name}">
          <link name="base"/><link name="moving"><inertial><mass value=".4"/>
          <inertia ixx=".01" iyy=".02" izz=".03" ixy="0" ixz="0" iyz="0"/></inertial></link>
          <joint name="joint" type="{kind}"><parent link="base"/><child link="moving"/>
          <origin xyz=".1 .2 .3" rpy="0 0 0"/><axis xyz="0 1 0"/>
          <limit lower="0" upper=".2" effort="25" velocity=".13"/>{dynamics}</joint></robot>''')
        doc['definition']['articulations'].append(dict(name=name,urdf_path=f'furnitures/{name}/model.urdf',
            T_world_root=np.eye(4).tolist(),initial_joints={'joint':.05},fixed_root=True,
            stiffness=1200.,damping=55.,gravity_compensation=False))
        doc['shape_estimates'][name]=dict(joint_friction=.15,static_friction_estimate=.6,
            dynamic_friction_estimate=.4,restitution_estimate=.02,contact_offset_m=.0005,rest_offset_m=0.)
        catalog.append(dict(name=name,units='metre',scale_baked=True,preview='previews/scene.jpg'))
    _write(source/'scene.json',doc);_write(source/'assets.json',dict(objects=catalog))
    _write(source/'sha256.json',{str(p.relative_to(source)):_hash(p) for p in source.rglob('*') if p.is_file() and p.name!='sha256.json'})
    delivery=_read(run/'delivery/delivery_manifest.json');delivery['runtime_sha256_manifest']=_hash(source/'sha256.json')
    _write(run/'delivery/delivery_manifest.json',delivery)
    before={str(p):_hash(p) for p in run.rglob('*') if p.is_file()}
    out=tmp_path/'configured_damping'
    prepare_agent_bundle(str(run),str(out),str(config))
    actual=_read(out/'scene.json');priors=_read(out/'model_parameters.json')
    for old,art in zip(doc['definition']['articulations'],actual['definition']['articulations']):
        assert art['stiffness']==1200.
        assert art['damping']==.2
        for key in ('initial_joints','fixed_root','gravity_compensation'):assert art[key]==old[key]
        expected=doc['shape_estimates'][art['name']]
        assert actual['shape_estimates'][art['name']]==expected
        original=ET.parse(source/art['urdf_path']);exported=ET.parse(out/art['urdf_path'])
        expected_dynamics=dict(damping='0.2')
        if art['name']=='drawer':expected_dynamics['friction']='.15'
        assert exported.find('joint/dynamics').attrib==expected_dynamics
        for query in ('joint/origin','joint/axis','joint/limit','link/inertial'):
            assert ET.tostring(exported.find(query))==ET.tostring(original.find(query))
        params=priors['articulations'][art['name']]
        assert params['stiffness']==1200. and params['damping']==.2 and params['joint_friction']==.15
        assert params['joints'][0]['dynamics']=={k:float(v) for k,v in expected_dynamics.items()}
        assert params['sha256']==_hash(out/art['urdf_path'])
    for original,exported in zip(doc['definition']['objects'],actual['definition']['objects']):
        assert {k:v for k,v in original.items() if k!='T_world_object'}=={k:v for k,v in exported.items() if k!='T_world_object'}
    assert before=={str(p):_hash(p) for p in run.rglob('*') if p.is_file()}
    for name,digest in _read(out/'sha256.json').items():assert _hash(out/name)==digest


@pytest.mark.parametrize('value', ['-1', 'nan', 'inf', 'true', '"0.2"'])
def test_reject_bad_damping(tmp_path,value):
    from scene_assets_mcp.agent_bundle import _bundle_physics
    config=tmp_path/'bundle.toml';config.write_text('[physics]\njoint_damping = '+value+'\n')
    with pytest.raises(ValueError):_bundle_physics(config)

@pytest.mark.parametrize('value', [0.0, .8])
def test_damping_override_and_fixed_joint_untouched(tmp_path,value):
    from scene_assets_mcp.agent_bundle import _bundle_physics,_set_joint_damping
    config=tmp_path/'bundle.toml';config.write_text('[physics]\njoint_damping = '+str(value)+'\n')
    assert _bundle_physics(config)['joint_damping']==value
    urdf=tmp_path/'model.urdf';urdf.write_text('<robot><joint type="fixed"><dynamics damping="7" friction="2"/></joint><joint type="revolute"><dynamics damping="1" friction="3"/></joint></robot>')
    document={'definition':{'articulations':[{'urdf_path':'model.urdf','damping':1,'stiffness':9}]}}
    _set_joint_damping(document,tmp_path,value)
    joints=ET.parse(urdf).getroot().findall('joint')
    assert joints[0].find('dynamics').attrib==dict(damping='7',friction='2')
    assert joints[1].find('dynamics').attrib==dict(damping=str(value),friction='3')
    assert document['definition']['articulations'][0]['stiffness']==9
