"""Single-view geometry hypotheses, diagnostic mass proxy and contact-only ranking."""
import numpy as np
import pytest

from roboeden_grasping.generator import GraspGenerator
from roboeden_pointcloud import RGBDImage
from roboeden_robot import RobotRegistry
from .test_generator import ROOT
from roboeden_grasping.generator import _backproject
from roboeden_grasping.height_field import height_columns


@pytest.fixture(scope='module')
def generator():
    return GraspGenerator(RobotRegistry(ROOT/'runtime/resources/robots').robot('fr3_real','gripper'))


def top_box():
    size=180;K=np.array([[500.,0,90],[0,500.,90],[0,0,1.]])
    T=np.diag([1.,-1.,-1.,1.]);T[2,3]=.4
    y,x=np.mgrid[:size,:size]
    mask=(np.abs((x+.5-90)*.34/500)<.0225)&(np.abs((y+.5-90)*.34/500)<.04)
    depth=np.where(mask,.34,.4).astype(np.float32)
    return RGBDImage(np.zeros((size,size,3),np.uint8),depth,K,T),mask


def oblique_box():
    """Analytic pinhole RGB-D of a box and plane; no simulator truth input."""
    size=120;K=np.array([[300.,0,60],[0,300.,60],[0,0,1.]])
    eye=np.array([.2,-.25,.25]);forward=np.array([0.,0.,.03])-eye;forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0.,0.,1.]);right/=np.linalg.norm(right)
    T=np.eye(4);T[:3,:3]=np.column_stack([right,np.cross(forward,right),forward]);T[:3,3]=eye
    y,x=np.mgrid[:size,:size];rays=np.stack([x+.5,y+.5,np.ones_like(x)],axis=-1)@np.linalg.inv(K).T@T[:3,:3].T
    with np.errstate(divide='ignore'):
        a=(np.array([-.0225,-.04,0.])-eye)/rays;b=(np.array([.0225,.04,.06])-eye)/rays
        near=np.minimum(a,b).max(-1);far=np.maximum(a,b).min(-1);floor=-eye[2]/rays[...,2]
    mask=(near>0)&(far>=near)&(near<floor)
    depth=np.where(mask,near,floor).astype(np.float32)
    return RGBDImage(np.zeros((size,size,3),np.uint8),depth,K,T),mask


def test_single_view_oblique_generate_and_rank_use_real_camera(generator):
    image,mask=oblique_box();original=image.T_world_camera.copy()
    with pytest.raises(ValueError,match='within 10 degrees'):
        generator.generate(image=image,mask=mask,support_plane=[0,0,1,0],view_mode='top_down')
    scene,_=_backproject(image,np.ones_like(mask))
    poses,scores=generator.generate(image=image,mask=mask,support_plane=[0,0,1,0],
        scene_pointcloud=scene,view_mode='single_view',num_grasps=30)
    assert len(poses)>0 and np.isfinite(scores.cpu().numpy()).all()
    assert generator.diagnostics['view_mode']=='single_view'
    assert generator.diagnostics['center_of_mass_source']=='partial_observation_height_columns'
    before=poses.clone()
    ranked,_=generator.rank(poses,image=image,mask=mask,support_plane=[0,0,1,0],
        scene_pointcloud=scene,view_mode='single_view',num_grasps=30)
    assert len(ranked)>0
    np.testing.assert_array_equal(poses.cpu().numpy(),before.cpu().numpy())
    np.testing.assert_array_equal(image.T_world_camera,original)


def test_single_view_overhead_matches_existing_geometry(generator):
    image,mask=top_box();kwargs=dict(image=image,mask=mask,support_plane=[0,0,1,0],num_grasps=30)
    a,s=generator.generate(**kwargs,view_mode='top_down')
    b,t=generator.generate(**kwargs,view_mode='single_view')
    np.testing.assert_array_equal(a.cpu().numpy(),b.cpu().numpy())
    np.testing.assert_array_equal(s.cpu().numpy(),t.cpu().numpy())


def test_single_view_without_plane_uses_only_observed_geometry(generator, monkeypatch):
    from roboeden_grasping import proposals
    image, mask = oblique_box()
    def no_invented_columns(*args, **kwargs):
        pytest.fail('Unobserved support must not create height columns or hidden sides')
    monkeypatch.setattr(proposals, 'height_columns', no_invented_columns)
    monkeypatch.setattr(proposals, 'section_sides', no_invented_columns)
    poses, scores = generator.generate(image=image, mask=mask, view_mode='single_view', num_grasps=30)
    assert generator.diagnostics['center_of_mass_source'] == 'visible_surface_centroid'
    assert not generator.diagnostics['support_available']
    assert np.isfinite(generator.diagnostics['center_of_mass_m']).all()
    original = poses.clone()
    ranked, ranked_scores = generator.rank(poses, image=image, mask=mask,
        view_mode='single_view', num_grasps=30)
    np.testing.assert_array_equal(original.cpu().numpy(), poses.cpu().numpy())
    assert np.isfinite(ranked_scores.cpu().numpy()).all()
    with pytest.raises(ValueError, match='support_plane'):
        generator.generate(image=image, mask=mask, view_mode='top_down')


def test_suspended_round_bar_without_plane_preserves_observation_limits(generator):
    size = 128
    K = np.array([[200., 0, 64.], [0, 200., 64.], [0, 0, 1.]])
    y, x = np.mgrid[:size, :size]
    rays = np.stack([x + .5, y + .5, np.ones_like(x)], axis=-1) @ np.linalg.inv(K).T
    # Ray intersections with a finite round bar along world Y; no floor pixels.
    a = rays[..., 0] ** 2 + 1
    discriminant = .6 ** 2 - 4 * a * (.3 ** 2 - .02 ** 2)
    z = (.6 - np.sqrt(np.maximum(discriminant, 0))) / (2 * a)
    mask = (discriminant > 0) & (np.abs(rays[..., 1] * z) < .06)
    image = RGBDImage(np.zeros((size, size, 3), np.uint8),
        np.where(mask, z, 0).astype(np.float32), K, np.eye(4))
    poses, scores = generator.generate(image=image, mask=mask, view_mode='single_view', num_grasps=40)
    assert np.isfinite(scores.cpu().numpy()).all()
    assert not generator.diagnostics['support_available']
    assert generator.diagnostics['center_of_mass_source'] == 'visible_surface_centroid'
    assert (generator.diagnostics['evidence'] == 'observed_contacts').all()
    if not len(poses):
        assert generator.diagnostics['needs_more_views']


def test_single_view_tangent_basis_handles_vertical_camera_image_axis():
    camera=np.eye(4);camera[:3,:3]=np.array([[0,0,1],[0,1,0],[-1,0,0]])
    columns=height_columns(np.array([[0,0,.02],[.01,0,.03],[0,.01,.025]]),
        np.array([0.,0.,1.,0.]),camera,.002,require_overhead=False)
    np.testing.assert_allclose(columns['basis'].T@columns['basis'],np.eye(3),atol=1e-12)
    assert np.isfinite(columns['center_of_mass']).all()


@pytest.mark.parametrize('axis',[[1.,0.,0.],[0.,0.,1.],[.6,0.,.8]])
def test_proposals_use_3d_closing_axes_and_full_roll(generator,axis):
    from roboeden_grasping.proposals import propose
    torch=generator.torch;axis=np.asarray(axis)
    points=np.stack([-axis*.02,axis*.02])+[0.,0.,.3]
    normals=np.stack([-axis,axis])
    p=torch.as_tensor(points,dtype=torch.float32,device='cuda:0')
    n=torch.as_tensor(normals,dtype=torch.float32,device='cuda:0')
    poses=propose(generator,p,n,np.array([0.,0.,1.,0.]),None,np.random.default_rng(0))
    R=poses[:,:3,:3]
    np.testing.assert_allclose(R.transpose(0,2,1)@R,np.broadcast_to(np.eye(3),R.shape),atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(R),1,atol=1e-6)
    np.testing.assert_allclose(np.abs(R[:,:,0]@axis),1,atol=1e-6)
    # Both approach signs and orthogonal rolls survive proposal construction.
    reference=R[0,:,2];directions=R[:,:,2]@reference
    assert directions.min()<-0.99 and directions.max()>0.99
    assert (np.abs(directions)<1e-5).any()
    assert len(np.unique(np.round(R[:,:,2],5),axis=0))>=generator.options.roll_samples


def test_public_single_view_includes_side_grasps(generator):
    image,mask=oblique_box();scene,_=_backproject(image,np.ones_like(mask))
    poses,_=generator.generate(image=image,mask=mask,support_plane=[0,0,1,0],
        scene_pointcloud=scene,view_mode='single_view',num_grasps=1000)
    assert len(poses)>0
    assert (np.abs(poses[:,2,2].cpu().numpy())<.35).any()


def test_single_overhead_contact_evidence_and_mass_proxy(generator):
    image,mask=top_box()
    poses,scores=generator.generate(image=image,mask=mask,support_plane=[0,0,1,0],view_mode='top_down',num_grasps=200)
    assert len(poses)>5
    assert (generator.diagnostics['evidence']=='section_hypothesis').all()
    assert generator.diagnostics['center_of_mass_source']=='uniform_density_height_columns'
    np.testing.assert_allclose(generator.diagnostics['center_of_mass_m'],[0,0,.03],atol=.001)
    assert np.all(np.diff(scores.cpu().numpy())<=0)


def test_mass_proxy_does_not_change_ranking(generator):
    image,mask=top_box()
    kwargs=dict(image=image,mask=mask,support_plane=[0,0,1,0],view_mode='top_down',num_grasps=200)
    first,s=generator.generate(**kwargs,center_of_mass=[0,0,.03])
    second,t=generator.generate(**kwargs,center_of_mass=[0,.025,.03])
    assert len(first)>0
    np.testing.assert_array_equal(first.cpu().numpy(),second.cpu().numpy())
    np.testing.assert_array_equal(s.cpu().numpy(),t.cpu().numpy())
    assert generator.diagnostics['center_of_mass_source']=='provided'


def test_height_column_centroid_is_volume_weighted_not_pixel_weighted():
    a,b=np.meshgrid(np.arange(-.02,.02,.002)+.001,np.arange(-.02,.02,.002)+.001)
    z=np.where(a<0,.02,.06)
    points=np.c_[a.ravel(),b.ravel(),z.ravel()]
    T=np.diag([1.,-1.,-1.,1.]);T[2,3]=.4
    column=height_columns(points,np.array([0.,0.,1.,0.]),T,.002)
    np.testing.assert_allclose(column['center_of_mass'],[.005,0,.025],atol=.001)


def test_outline_does_not_invent_support_at_image_crop(generator):
    image,mask=top_box()
    mask[:]=True;image.depth[:]=.34
    poses,_=generator.generate(image=image,mask=mask,support_plane=[0,0,1,0],view_mode='top_down')
    assert not len(poses)


def test_short_object_uses_partial_pad(generator):
    from roboeden_pointcloud import voxelize,to_pointcloud
    image,mask=top_box()
    image.depth[:]=np.where(mask,.388,.4)  # 12 mm tall, below full fingertip depth.
    target=to_pointcloud(voxelize([RGBDImage(image.rgb,np.where(mask,image.depth,0),image.K,image.T_world_camera)]))
    scene=to_pointcloud(voxelize([image]))
    poses,_=generator.generate(image=image,mask=mask,support_plane=[0,0,1,0],view_mode='top_down',
        collision_pointcloud=target,scene_pointcloud=scene)
    assert len(poses)>5
    assert (generator.diagnostics['left_area_m2']>=generator.options.surface_spacing_m**2).all()


@pytest.mark.parametrize('kwargs',[dict(view_mode='unknown'),dict(center_of_mass=[0,np.nan,0]),dict(center_of_mass=[0,0]),dict(view_mode='top_down')])
def test_bad_ranking_inputs(generator,kwargs):
    with pytest.raises(ValueError):
        generator.generate(np.ones((10,3)),**kwargs)


def test_eight_mm_plate_uses_partial_contact_and_local_pointcloud_lift(generator):
    from roboeden_pointcloud import voxelize,to_pointcloud
    image,mask=top_box();image.depth[:]=np.where(mask,.392,.4)
    target=to_pointcloud(voxelize([RGBDImage(image.rgb,np.where(mask,image.depth,0),image.K,image.T_world_camera)]))
    scene=to_pointcloud(voxelize([image]))
    poses,_=generator.generate(image=image,mask=mask,support_plane=[0,0,1,0],view_mode='top_down',
        collision_pointcloud=target,scene_pointcloud=scene)
    assert len(poses)>0
    assert 'table_point_envelope_m' not in generator.diagnostics
    assert generator.diagnostics['depth_passed'].all()
    assert not generator.diagnostics['requires_bilateral_evidence']


def test_cup_rim_can_be_pinched_without_enclosing_cup(generator):
    image,mask=top_box();y,x=np.mgrid[:180,:180]
    radius=np.hypot(x+.5-90,y+.5-90)*.34/500
    mask[:]=radius<.049
    image.depth[:]=np.where(radius<.043,.395,np.where(mask,.34,.4))
    poses,_=generator.generate(image=image,mask=mask,support_plane=[0,0,1,0],view_mode='top_down')
    assert len(poses)>0
    assert (generator.diagnostics['predicted_width_m']<.025).any()


def test_rank_preserves_input_array_and_maps_adjusted_outputs(generator):
    image,mask=top_box()
    poses,_=generator.generate(image=image,mask=mask,support_plane=[0,0,1,0],view_mode='top_down',num_grasps=30)
    proposals=poses.cpu().numpy();original=proposals.copy()
    ranked,scores=generator.rank(proposals,image=image,mask=mask,support_plane=[0,0,1,0])
    assert len(ranked)>0
    np.testing.assert_array_equal(proposals,original)
    diag=generator.diagnostics;expected=original[diag['depth_parent_indices']].copy()
    expected[:,:3,3]+=diag['depth_shift_m'][:,None]*expected[:,:3,2]
    np.testing.assert_array_equal(ranked.cpu().numpy(),expected[diag['output_indices']])
    assert np.all(np.diff(scores.cpu().numpy())<=0)
    assert generator.diagnostics['stage_order'][0]=='deepest_depth'


def test_rank_empty_and_nonrigid_contract(generator):
    image,mask=top_box()
    poses,scores=generator.rank(np.empty((0,4,4)),image=image,mask=mask,support_plane=[0,0,1,0])
    assert poses.shape==(0,4,4) and scores.shape==(0,)
    with pytest.raises(ValueError):
        generator.rank(np.zeros((1,4,4)),image=image,mask=mask,support_plane=[0,0,1,0])
    mask[:]=False
    image.T_world_camera[:3,:3]=np.eye(3)
    empty,_=generator.rank(np.eye(4)[None],image=image,mask=mask,support_plane=[0,0,1,0])
    assert empty.shape==(0,4,4)
    assert generator.diagnostics['output_indices'].shape==(0,)
    assert not generator.diagnostics['requires_bilateral_evidence']
