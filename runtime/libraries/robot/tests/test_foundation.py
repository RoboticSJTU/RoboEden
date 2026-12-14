from pathlib import Path
import numpy as np
import pytest
from roboeden_robot import RobotRegistry, CommandState, merge_attachments
ROOT=Path(__file__).resolve().parents[4]


def test_command_does_not_derive_from_asymmetric_fingers():
    state=CommandState.from_feedback(dict(arm_target=[.1]*7,gripper_target=1.,command_id=4))
    command=state.command();assert command[-1]==1
    assert state.command(gripper=0)[-1]==0
    command[0]=9;assert state.arm_target[0]==.1
    with pytest.raises(KeyError):CommandState.from_feedback({})


def test_merge_preserves_views_and_radii():
    t=np.eye(4);t[0,3]=1
    a={'spheres':np.array([[0,0,0,.02]]),'T_eef_object':t}
    b={'spheres':np.array([[0,0,0,.03]]),'T_eef_object':np.eye(4)}
    merged=merge_attachments([a,b]);np.testing.assert_allclose(merged['spheres'],[[1,0,0,.02],[0,0,0,.03]])
    assert a['spheres'][0,0]==0


def test_native_reusable_context_and_filter_indices():
    mp=RobotRegistry(ROOT/'runtime/resources/robots').robot('fr3_real').motion_planning
    q=mp.configuration(mp.limits.mean(axis=1))
    cloud=np.array([[8,8,8],[8,8,8],[9,9,9]],np.float32)
    ids=mp.filter_self_from_pointcloud(cloud,q,return_indices=True)
    np.testing.assert_array_equal(cloud[ids],mp.filter_self_from_pointcloud(cloud,q))
    ctx=mp.prepare_context(pointcloud=cloud)
    assert mp.validate(q,context=ctx)==mp.validate(q,pointcloud=cloud)
    with pytest.raises(ValueError):mp.validate(q,context=ctx,pointcloud=cloud)
    goal=mp.eefk(q[None])
    a=mp.ik(goal,reference_joints=q,retry_configs=q[:7][None],num_retries=1,context=ctx)
    b=mp.ik(goal,reference_joints=q,retry_configs=q[:7][None],num_retries=1,context=ctx)
    np.testing.assert_allclose(a.solutions,b.solutions)
    assert len(mp._cuda_kinematics()._solver_cache)==1


@pytest.mark.parametrize('kept', [[0,1,3], [1,3], [], [3,0]])
def test_filter_row_identity_duplicates_and_subsequence_contract(monkeypatch, kept):
    mp=RobotRegistry(ROOT/'runtime/resources/robots').robot('fr3_real').motion_planning
    q=mp.configuration(mp.limits.mean(axis=1))
    cloud=np.array([[8,0.,8],[8,-0.,8],[9,9,9],[10,10,10]],np.float32)
    filtered=cloud[kept].copy()
    # A native adapter may canonicalize zero signs; row matching still follows
    # numerical coordinates, and must retain the original ordered row IDs.
    filtered[filtered==0]=0
    # Exercise the coordinate-only fallback when the native row API is absent.
    monkeypatch.delattr(mp.native, '_filter_rows', raising=False)
    monkeypatch.setattr(mp.native,'filter_self_from_pointcloud',lambda *args:filtered.tolist())
    if kept==[3,0]:
        with pytest.raises(RuntimeError,match='subsequence'):
            mp.filter_self_from_pointcloud(cloud,q,return_indices=True)
    else:
        ids=mp.filter_self_from_pointcloud(cloud,q,return_indices=True)
        np.testing.assert_array_equal(cloud[ids],filtered)
        assert len(ids)==len(kept) and np.all(ids[1:]>ids[:-1])
