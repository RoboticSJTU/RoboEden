"""Private, single-layout CUDA graphs for the pinned PK 0.10 eager solver.

The chain lock spans the solve. Intermediate buffers must be consumed before
the next replay. Public FK and IK results are always copied to host memory.
"""

from collections import namedtuple
from functools import lru_cache
from threading import Lock
import warnings


_capture_lock = Lock()
_Layout = namedtuple("_Layout", "device shape stride stream inference")
_Entry = namedtuple("_Entry", "layout capture")
_Capture = namedtuple("_Capture", "static graph outputs")
_MAX_FRAME_INSTANCES = 65536


@lru_cache(maxsize=1)
def _capture_stream(torch, device):
    # Sharing a capture stream avoids allocating a BLAS workspace per layout.
    return torch.cuda.Stream(device=device)


class _InvalidCapture(RuntimeError):
    """A failed capture can invalidate the CUDA generator state."""


class _Replay:
    """One independent private pool per calculation per model, bounded by input size."""

    def __init__(self, torch, eager):
        self.torch = torch
        self.eager = eager
        self.entry = None
        self.disabled = False

    def _supported(self, tensor):
        torch = self.torch
        return (
            not self.disabled
            and tensor.is_cuda
            and tensor.dtype == torch.float32
            and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled()
            and not torch.cuda.is_current_stream_capturing()
        )

    def _capture(self, inputs, owner):
        torch = self.torch
        static = tuple(t.clone(memory_format=torch.preserve_format) for t in inputs)
        stream = _capture_stream(torch, inputs[0].device)
        stream.wait_stream(owner)
        try:
            with torch.cuda.stream(stream):
                self._compute(*static)
                graph = torch.cuda.CUDAGraph()
                # Keep the previous graph alive until its pool has a new owner.
                pool = self.entry.capture.graph.pool() if self.entry is not None else None
                graph.capture_begin(pool=pool, capture_error_mode="thread_local")
                try:
                    outputs = self._compute(*static)
                finally:
                    try:
                        graph.capture_end()
                    except RuntimeError as exc:
                        raise _InvalidCapture("CUDA capture invalidated. Restart the worker.") from exc
        finally:
            owner.wait_stream(stream)
        return _Capture(static, graph, outputs)

    def _replay(self, *inputs):
        torch = self.torch
        primary = inputs[0]
        owner = torch.cuda.current_stream(primary.device)
        key = _Layout(
            primary.device,
            primary.shape,
            primary.stride(),
            owner.cuda_stream,
            torch.is_inference_mode_enabled(),
        )
        if self.entry is None or key != self.entry.layout:
            try:
                with _capture_lock:
                    self.entry = _Entry(key, self._capture(inputs, owner))
            except _InvalidCapture:
                raise
            except RuntimeError as error:
                self.entry = None
                self.disabled = True
                warnings.warn(
                    f"{type(self).__name__} capture unavailable, using eager solver: {error}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return None
        static, graph, outputs = self.entry.capture
        for dst, src in zip(static, inputs, strict=True):
            dst.copy_(src)
        graph.replay()
        return outputs


class JacobianReplay(_Replay):
    """Capture forward kinematics and the geometric Jacobian together."""

    def __init__(self, torch, chain):
        super().__init__(torch, chain.jacobian_tensor)
        self.frames = chain._num_frames

    def _compute(self, q):
        return self.eager(q, True)

    def __call__(self, q, ret_eef_pose=False):
        if (
            ret_eef_pose
            and self._supported(q)
            and q.ndim == 2
            and (q.is_contiguous() or q.T.is_contiguous())
            and 0 < len(q) * self.frames <= _MAX_FRAME_INSTANCES
        ):
            result = self._replay(q)
            if result is not None:
                return result
        return self.eager(q, ret_eef_pose)


class PoseStepReplay(_Replay):
    """Replay PK's pose residual and preserve the eager checked linear solve."""

    def _compute(self, poses, positions, orientations):
        from pytorch_kinematics.transforms import rotation_conversions as rotation

        torch = self.torch
        translation = positions[:, None] - poses[..., :3, 3]
        current = rotation.matrix_to_quaternion(poses[..., :3, :3])
        # PK's quaternion_invert uploads a sign vector on every call.
        # Conjugate on device so the graph contains no host tensor creation.
        inverse = torch.cat((current[..., :1], -current[..., 1:]), dim=-1)
        relative = rotation.quaternion_multiply(orientations[:, None], inverse)
        angle = rotation.quaternion_to_axis_angle(relative)
        return torch.cat((translation, angle), dim=-1).reshape(-1, 6, 1)

    def __call__(
        self,
        m_flat,
        target_pos,
        target_wxyz,
        J,
        reg_matrix,
        num_retries,
        lm_damping=0.0,
        task_weight=None,
    ):
        torch = self.torch
        error = None
        if (
            self._supported(m_flat)
            and 0 < len(m_flat) <= 8192
            and target_pos.dtype == target_wxyz.dtype == m_flat.dtype
            and target_pos.device == target_wxyz.device == m_flat.device
        ):
            # The leading two dimensions fully determine both target shapes.
            poses = m_flat.view(-1, num_retries, 4, 4)
            error = self._replay(poses, target_pos, target_wxyz)
        if error is None:
            return self.eager(
                m_flat, target_pos, target_wxyz, J, reg_matrix, num_retries, lm_damping, task_weight
            )

        # Same weighted damped least-squares system as PK 0.10. Keep solve()
        # outside capture so singular matrices raise through the original API.
        weighted, rhs = J, error
        if task_weight is not None:
            weights = task_weight.reshape(1, 6, 1)
            weighted, rhs = weights * J, weights * error
        transpose = weighted.transpose(1, 2)
        system = weighted @ transpose + reg_matrix
        if lm_damping > 0:
            damping = lm_damping * (rhs * rhs).sum(dim=1, keepdim=True)
            system = system + damping * torch.eye(6, device=J.device, dtype=J.dtype)
        return transpose @ torch.linalg.solve(system, rhs), error.clone()
