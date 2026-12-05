"""Observed contact support for concave, tapered and thin geometry."""
import numpy as np
from roboeden_grasping.generator import GraspGenerator
from .test_generator import generator, gripper, box


def test_outward_wedge_not_accepted_as_bilateral(gripper, tmp_path):
    gen = GraspGenerator(gripper)
    # Both normals have -Z components: compression pushes the object +Z.
    y, z = np.meshgrid(np.linspace(-.02, .02, 25), np.linspace(-.02, .02, 25))
    n = np.array([[-1, 0, -.4], [1, 0, -.4]])
    n /= np.linalg.norm(n, axis=1)[:, None]
    p = np.concatenate([np.c_[-.02-.4*z.ravel(), y.ravel(), z.ravel()],
                        np.c_[.02+.4*z.ravel(), y.ravel(), z.ravel()]])
    normals = np.repeat(n, y.size, axis=0)
    poses, _ = gen.generate(p.astype(np.float32), normals=normals, num_grasps=40)
    # Some rolls can orient ejection inward; no returned grasp may have an
    # outward compression component exceeding the documented threshold.
    if len(poses):
        R = poses[:, :3, :3].cpu().numpy()
        local_sum = np.einsum('j,bjk->bk', n.sum(axis=0), R)
        assert (-local_sum[:, 2] < gen.options.friction_coefficient*.7).all()


def test_large_friction_violation_not_repaired_by_score(gripper, tmp_path):
    gen = GraspGenerator(gripper)
    p, n = box()
    n[:] = [0, 0, 1]  # No opposed normal pair anywhere.
    assert len(gen.generate(p, normals=n)[0]) == 0


def test_local_grasp_does_not_require_entire_concave_object_inside_jaws(generator):
    p,n=box()
    # A remote part of the SAME segmented object lies along the same closing
    # ray but well outside the hand. It must remain an obstacle, not be mistaken
    # for the opposing contact of this local grasp.
    remote=p[n[:,0]>0].copy();remote[:,0]=.16
    points=np.vstack([p,remote]);normals=np.vstack([n,np.tile([1,0,0],(len(remote),1))])
    poses,_=generator.generate(points,normals=normals,num_grasps=40,seed=11)
    assert len(poses)>0
    centers=poses[:,:3,3].cpu().numpy()+np.einsum('bij,j->bi',poses[:,:3,:3].cpu().numpy(),generator.geometry.pad_center)
    assert (np.abs(centers[:,0])<.06).all()
    assert (generator.diagnostics['evidence']=='two_sided').all()


def test_two_millimetre_observed_wall_is_not_arbitrarily_too_thin(generator):
    p,n=box(spacing=.001,extents=(.002,.04,.045))
    poses,_=generator.generate(p,normals=n,num_grasps=12,seed=8)
    assert len(poses)>0


def test_staggered_samples_on_opposed_thin_patches_are_not_required_collinear(generator):
    yz=np.linspace(-.025,.025,26)
    y,z=np.meshgrid(yz,yz)
    left=np.c_[np.full(y.size,-.0006),y.ravel(),z.ravel()]
    right=np.c_[np.full(y.size,.0006),y.ravel()+.001,z.ravel()+.001]
    p=np.vstack([left,right]).astype(np.float32)
    n=np.repeat([[-1.,0,0],[1.,0,0]],y.size,axis=0)
    # No raw pixel pair has a chord inside the friction cone. The continuous
    # observed patches overlap, so the physical pad support must still work.
    poses,_=generator.generate(p,normals=n,num_grasps=10,seed=31)
    assert len(poses)>0
    assert (generator.diagnostics['evidence']=='two_sided').all()


def test_thin_opposed_surfaces_survive_same_global_sampling_cell(generator):
    yz=np.linspace(-.025,.025,26)
    y,z=np.meshgrid(yz,yz)
    left=np.c_[np.full(y.size,.0502),y.ravel(),z.ravel()]
    right=np.c_[np.full(y.size,.0514),y.ravel()+.001,z.ravel()+.001]
    points=np.vstack([left,right]).astype(np.float32)
    normals=np.repeat([[-1.,0,0],[1.,0,0]],y.size,axis=0)
    # Both faces have floor(x/2mm)==25: spatial-only reduction would discard
    # the right face. Keep observed orientation/view classes inside each cell.
    poses,_=generator.generate(points,normals=normals,num_grasps=10,seed=31)
    assert len(poses)>0


def test_first_contact_planes_are_centered_despite_stepped_surface(generator):
    yz=np.linspace(-.025,.025,26)+.0003
    y,z=np.meshgrid(yz,yz)
    left=np.c_[np.full(y.size,-.02),y.ravel(),z.ravel()]
    right=np.c_[np.where(z.ravel()>0,.022,.02),y.ravel(),z.ravel()]
    p=np.vstack([left,right]).astype(np.float32)
    n=np.repeat([[-1.,0,0],[1.,0,0]],y.size,axis=0)
    poses,_=generator.generate(p,normals=n,num_grasps=30,seed=14)
    assert len(poses)>0
    for T in poses.cpu().numpy():
        local=(p-T[:3,3])@T[:3,:3]-generator.geometry.pad_center
        region=(np.abs(local[:,1:])<generator.geometry.pad_half-generator.options.edge_margin_m).all(axis=1)
        region&=np.abs(local[:,0])<generator.geometry.open_gap/2+generator.options.contact_tolerance_m
        assert abs(local[region,0].max()+local[region,0].min())<1e-5
