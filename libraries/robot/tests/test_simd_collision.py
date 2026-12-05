"""Cross-configuration SIMD masks versus the unchanged upstream scalar kernel."""
import os
import json
from pathlib import Path
import numpy as np
import pytest
from roboeden_robot import RobotRegistry

ROOT = Path(__file__).resolve().parents[3]


def fk(model, joints):
    return np.asarray([[s.x, s.y, s.z, s.r] for s in model.native.fk(joints)], dtype='f4')


def attachment(model, spheres, transform):
    result = model.backend.Attachment(np.ascontiguousarray(transform, dtype='f4'))
    result.add_spheres([model.backend.Sphere(row[:3], float(row[3])) for row in spheres])
    return result


def environment(model, *, pointcloud=None, point_radius=0., spheres=None,
                attachment=None, query_radius_range=None):
    result = model.backend.Environment()
    if pointcloud is not None and len(pointcloud):
        low, high = query_radius_range or model.native.min_max_radii()
        result.add_pointcloud(np.asarray(pointcloud, dtype='f4').tolist(), float(low), float(high), float(point_radius))
    if spheres is not None:
        for row in spheres:
            result.add_sphere(model.backend.Sphere(list(row[:3]), float(row[3])))
    if attachment is not None:
        result.attach(attachment)
    return result

@pytest.fixture(scope='module')
def registry():
    return RobotRegistry(ROOT/'resources/robots', native_dir=os.environ.get('ROBOEDEN_VAMP_NATIVE_DIR'))

@pytest.fixture(params=['robot', 'gripper'])
def model(registry, request):
    return registry.robot('libero_panda', request.param).motion_planning

def states(model, n=33):
    rng = np.random.default_rng(8192)
    q = rng.uniform(model.limits[:, 0], model.limits[:, 1], (n, len(model.joint_names))).astype('f4')
    q[::3] = model.limits.mean(axis=1)
    return q

def compare(model, q, env):
    before = q.copy()
    expected = np.array([model.native.validate(row, env, False) for row in q])
    actual = model.native.validate(q, env, False)
    assert actual.shape == (len(q),) and actual.dtype == bool
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(q, before)
    return actual

# Empty, scalar, short lane, full lane and first tail; large batches below.
@pytest.mark.parametrize('n', [0, 1, 7, 8, 9])
def test_shapes_tail_and_scalar_oracle(model, n):
    q = states(model, n+1)[:n]
    expected = compare(model, q, environment(model))
    result = model.validate(q)
    assert result.shape == (n,) and result.dtype == bool
    np.testing.assert_array_equal(result, expected)
    one = states(model, 1)[0]
    assert isinstance(model.validate(one), bool)
    assert isinstance(model.validate(dict(zip(model.joint_names, one))), bool)

@pytest.mark.parametrize('geometry', ['sphere', 'cloud', 'capsule', 'rotated_capsule', 'box', 'rotated_box', 'heightfield'])
def test_environment_masks_match_scalar(model, geometry):
    q = states(model)
    center = fk(model, q[0])[-1, :3]
    env = environment(model)
    b = model.backend
    if geometry == 'sphere':
        env.add_sphere(b.Sphere(center, .004))
    elif geometry == 'cloud':
        rng = np.random.default_rng(12)
        cloud = np.concatenate([center[None], rng.uniform(-1, 1, (100,3))]).astype('f4')
        env = environment(model, pointcloud=cloud, point_radius=.002)
    elif 'capsule' in geometry:
        env.add_capsule(b.Cylinder(center, [0,.7,0] if geometry.startswith('rotated') else [0,0,0], .005, .04))
    elif 'box' in geometry:
        env.add_cuboid(b.Cuboid(center, [.3,.7,.2] if geometry.startswith('rotated') else [0,0,0], [.01]*3))
    else:
        env.add_heightfield(b.make_heightfield([0,0,-.02], [1.,1.,1.], [3,3], [0.]*9))
    compare(model, q, env)

@pytest.mark.parametrize('pointcloud', [False, True])
def test_attachment_masks_with_moving_rotating_eef(model, pointcloud):
    q=states(model)
    transform=np.eye(4, dtype='f4');transform[:3,3]=[.06,-.03,.3]
    transform[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]]
    payload=attachment(model, [[0,0,0,.012],[.04,0,0,.008]],transform)
    center=(np.asarray(model.native.eefk(q[0]))@transform)[:3,3]
    env=environment(model, attachment=payload,
        pointcloud=[center,[3,3,3]] if pointcloud else None,
        spheres=None if pointcloud else [[*center,.005]], query_radius_range=(.001,.2))
    result=compare(model,q,env)
    assert not result[0]

@pytest.mark.parametrize('n',[7,8,9,33])
def test_one_colliding_lane_does_not_reject_others(registry,n):
    m=registry.robot('libero_panda','gripper').motion_planning
    open_q=np.array([.04,-.04],dtype='f4');closed=np.zeros(2,dtype='f4')
    a,b=fk(m, open_q),fk(m, closed)
    center=next(s[:3] for s in b if np.all(np.linalg.norm(a[:,:3]-s[:3],axis=1)>a[:,3]+.0001))
    env=environment(m, pointcloud=[center])
    q=np.tile(open_q,(n,1));q[n//2]=closed
    result=compare(m,q,env)
    assert result.sum()==n-1


def test_native_bounds_and_package_validation(model):
    q=states(model,9);q[1]=model.limits[:,1]+.1
    expected=[model.native.validate(row,environment(model),True) for row in q]
    np.testing.assert_array_equal(model.native.validate(q,environment(model),True),expected)
    assert not expected[1]
    with pytest.raises(ValueError):model.validate(q)
    q[1]=np.nan
    with pytest.raises(ValueError):model.validate(q)
    with pytest.raises(ValueError):model.native.validate(q,environment(model))
    with pytest.raises(ValueError):model.native.validate(np.zeros((2,len(model.joint_names)+1),dtype='f4'),environment(model))
    with pytest.raises(ValueError):model.validate(np.zeros((2,len(model.joint_names)+1)))


def test_noncontiguous_and_double_input(model):
    q=states(model,34)[::2]
    assert not q.flags.c_contiguous
    compare(model,q,environment(model))
    np.testing.assert_array_equal(model.native.validate(q,environment(model)),model.validate(q.astype('f8')))
    np.testing.assert_array_equal(model.native.validate(q[::-1],environment(model)),model.validate(q)[::-1])


def test_polytope_explicit_rejection_scalar_unchanged(model):
    env=environment(model);b=model.backend
    corners=np.array([[x,y,z] for x in [3,3.1] for y in [3,3.1] for z in [3,3.1]],dtype='f4')
    env.add_polytope(b.ConvexPolytope(corners))
    q=states(model,1)
    assert isinstance(model.native.validate(q[0],env,False),bool)
    with pytest.raises(ValueError,match='SIMD GJK'):model.native.validate(q,env,False)


def test_locked_native_projection(registry):
    m=registry.robot('libero_panda').motion_planning;q=states(m,17);q[:,7:]=[.025,-.025]
    locked=getattr(m.backend,m.spec.module+'_locked')
    locked._set_fixed(q[0])
    env=environment(m)
    np.testing.assert_array_equal(locked.validate(q[:,:7],env), m.native.validate(q,env,False))


def test_boundary_predicates_and_many_blocks(registry):
    model=registry.robot('libero_panda','gripper').motion_planning
    q=states(model,257)
    sphere=fk(model, q[0])[-1]
    tangent=np.float32(sphere[0]+sphere[3]+np.float32(.002))
    for x in [np.nextafter(tangent,np.float32(-np.inf)),tangent,np.nextafter(tangent,np.float32(np.inf))]:
        center=[x,*sphere[1:3]]
        compare(model,q,environment(model, spheres=[[*center,.002]]))
        compare(model,q,environment(model, pointcloud=[center],point_radius=.002))


def test_raw_native_empty_one_and_bounds_toggle(model):
    d=len(model.joint_names);env=environment(model)
    result=model.native.validate(np.empty((0,d),dtype='f4'),env)
    assert result.shape==(0,) and result.dtype==bool
    q=states(model,9);q[2]=model.limits[:,1]+.01
    for bounds in [False,True]:
        expected=[model.native.validate(row,env,bounds) for row in q]
        np.testing.assert_array_equal(model.native.validate(q,env,bounds),expected)
    assert model.native.validate(q[:1],env).shape==(1,)


def test_published_debug_oracle_and_collision_order(registry):
    """Oracle captured from the original fully unrolled O1 publication."""
    fixture = json.loads((Path(__file__).parent/'fixtures/panda_debug_oracle.json').read_text())
    model = registry.robot('libero_panda').motion_planning
    assert model.spec.identity()['hashes']['header'] == fixture['model_header_sha256']
    q = np.asarray(fixture['states'], dtype='f4')
    for scene in fixture['scenes']:
        env = environment(model, **scene['environment'])
        np.testing.assert_array_equal(model.native.validate(q, env, False), [x['valid'] for x in scene['expected']])
        for state, expected in zip(q, scene['expected']):
            contacts, pairs = model.native.debug(state, env)
            assert {str(i): c for i, c in enumerate(contacts) if c} == expected['environment_contacts']
            assert [list(pair) for pair in pairs] == expected['self_pairs']
