"""Numerical and lifetime checks against the pinned eager solver."""
import pytest
import torch
from pytorch_kinematics.ik import _ik_step_kernel
from pytorch_kinematics.transforms.rotation_conversions import quaternion_to_matrix
from roboeden_robot.motion_planning._jacobian import PoseStepReplay


def inputs(count, retries, damping, weights):
    def rand(*shape):
        return torch.randn(*shape, device="cuda:0")
    n = count * retries
    m = torch.eye(4,device="cuda:0").repeat(n,1,1)
    m[:, :3, :3] = quaternion_to_matrix(rand(n,4))
    m[:, :3, 3] = rand(n,3)
    q = torch.nn.functional.normalize(rand(count,4))
    q[0] = q.new_tensor([0.,1.,0.,0.])
    m[0, :3, :3] = torch.eye(3,device=m.device)
    return (m, rand(count,3), q, rand(n,7,6).transpose(1,2),
            torch.eye(6,device=m.device) * .01, retries, damping,
            rand(6).abs() if weights else None)


@torch.no_grad()
@pytest.mark.parametrize("damping", [0., .2])
@pytest.mark.parametrize("weights", [True, False])
def test_step(damping, weights):
    step = PoseStepReplay(torch, _ik_step_kernel)
    for count, retries in [(6,4),(6,4),(12,2),(1,1),(60,8)]:
        args = inputs(count,retries,damping,weights)
        expected = _ik_step_kernel(*args)
        actual = step(*args)
        assert step.entry is not None and not step.disabled
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        step(*inputs(count,retries,damping,weights))
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        # An invalid capture can poison the next generator request.
        assert torch.rand(1,device="cuda:0").isfinite().all()


@torch.no_grad()
def test_singular_system():
    step = PoseStepReplay(torch, _ik_step_kernel)
    args = inputs(3,2,0.,False)
    args[3].zero_()
    args[4].zero_()
    with pytest.raises(torch.linalg.LinAlgError):
        step(*args)
