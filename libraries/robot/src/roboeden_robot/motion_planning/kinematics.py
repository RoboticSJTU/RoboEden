"""CUDA adaptation of published sphere URDFs to PyTorch Kinematics.

Imported lazily: VAMP-only operations do not initialize PyTorch or CUDA.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import json
import xml.etree.ElementTree as ET

import numpy as np

from ..config import local_path, sha256


@dataclass(frozen=True)
class IKResult:
    """Native IK attempts in serial-chain order, exported as owned NumPy arrays."""
    joint_names: tuple[str, ...]
    solutions: np.ndarray
    converged: np.ndarray
    err_pos: np.ndarray
    err_rot: np.ndarray
    iterations: int
    device: str


def target_matrices(target_poses):
    """Validate root-to-EEF target batches before GPU conversion."""
    targets = np.asarray(target_poses, dtype=np.float64)
    if targets.ndim != 3 or targets.shape[1:] != (4, 4) or not np.isfinite(targets).all():
        raise ValueError('target_poses must be finite (B,4,4) transforms')
    rotations = targets[:, :3, :3]
    if (not np.allclose(targets[:, 3, :], [0, 0, 0, 1], atol=1e-6, rtol=0)
            or not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-5, rtol=0)
            or not np.allclose(np.linalg.det(rotations), 1, atol=1e-5, rtol=0)):
        raise ValueError('target_poses must contain rigid transforms')
    with np.errstate(over='ignore'):
        targets = targets.astype(np.float32)
    if not np.isfinite(targets).all():
        raise ValueError('target_poses must be representable as float32')
    return targets


class CUDAKinematics:
    def __init__(self, model):
        import torch
        import pytorch_kinematics as pk

        if not torch.cuda.is_available():
            raise RuntimeError('Batch FK/IK requires CUDA; CPU fallback is disabled')
        self.torch, self.pk, self.model = torch, pk, model
        self.device = torch.device('cuda:0')
        metadata = json.loads(model.spec.manifest.read_text())
        paths = {key: local_path(metadata[key], model.spec.manifest.parent)
                 for key in ('sphere_urdf', 'spheres_json')}
        for key, path in paths.items():
            if sha256(path) != model.spec.hashes[key]:
                raise ValueError(f'Published {key} changed; reload the model')
        urdf = ET.parse(paths['sphere_urdf']).getroot()
        # Kinematics uses link/joint frames; sphere geometry is loaded separately.
        # Omit render/collision tags from the in-memory parser input only.
        for link in urdf.findall('link'):
            for element in list(link):
                if element.tag in ('visual', 'collision'):
                    link.remove(element)
        self.chain = pk.build_chain_from_urdf(ET.tostring(urdf))
        names = self.chain.get_joint_parameter_names()
        from ..joint_coupling import JointCoupling
        self.coupling = JointCoupling(urdf)
        if set(names) != set(self.coupling.full_names):
            raise ValueError('GPU/VAMP joint mapping mismatch')
        self.indices, multipliers, offsets = self.coupling.tensor_parameters(names,list(model.joint_names))
        self.multipliers=torch.tensor(multipliers,device=self.device,dtype=torch.float32)
        self.offsets=torch.tensor(offsets,device=self.device,dtype=torch.float32)
        self.serial = pk.SerialChain(self.chain, model.spec.end_effector).to(
            device=self.device, dtype=torch.float32)
        self.chain = self.chain.to(device=self.device, dtype=torch.float32)
        self.joint_names = tuple(self.serial.get_joint_parameter_names())
        self.ik_indices = [model.joint_names.index(n) for n in self.joint_names]
        self.limits = model.limits[self.ik_indices].copy()
        self.eef_index = int(self.chain.get_frame_indices(model.spec.end_effector)[0])
        records = json.loads(paths['spheres_json'].read_text())
        links, spheres = [], []
        for record in records:
            balls = record['spheres']
            links.extend([int(self.chain.get_frame_indices(record['link'])[0])] * len(balls))
            spheres.extend(balls)
        balls = np.asarray(spheres, dtype=np.float32)
        if (balls.shape != (model.native.n_spheres(), 4) or not np.isfinite(balls).all()
                or np.any(balls[:, 3] <= 0)):
            raise ValueError('Published sphere layout does not match native model')
        self.links = torch.tensor(links, device=self.device, dtype=torch.long)
        self.balls = torch.tensor(balls, device=self.device)
        self.sphere_order = None

    def transforms(self, values):
        th = self.torch.tensor(values[:, self.indices], device=self.device, dtype=self.torch.float32)*self.multipliers+self.offsets
        return self.chain.forward_kinematics_tensor(th)

    def sphere_tensor(self, values):
        transforms = self.transforms(values)[self.links].transpose(0, 1)
        centers = (transforms[..., :3, :3] @ self.balls[None, :, :3, None]).squeeze(-1)
        centers = centers + transforms[..., :3, 3]
        radii = self.balls[None, :, 3:4].expand(len(values), -1, -1)
        return self.torch.cat((centers, radii), dim=-1)

    def prepare_sphere_order(self):
        # Cricket may reorder spheres. Resolve the permutation once, without
        # changing the established fk kernel-order contract. Multiple
        # configurations distinguish spheres which overlap in a single pose.
        from scipy.optimize import linear_sum_assignment
        model = self.model
        rng = np.random.default_rng(1701)
        probes = rng.uniform(model.limits[:, 0], model.limits[:, 1], (3, len(model.joint_names))).astype(np.float32)
        gpu = self.sphere_tensor(probes).cpu().numpy()
        native = np.array([[[s.x, s.y, s.z, s.r] for s in model.native.fk(q)] for q in probes],
                          dtype=np.float32)
        cost = np.max(np.abs(native[:, :, None, :] - gpu[:, None, :, :]), axis=(0, 3))
        rows, columns = linear_sum_assignment(cost)
        if np.max(cost[rows, columns]) > 2e-5:
            raise ValueError('GPU sphere FK does not match the published VAMP geometry')
        self.sphere_order = self.torch.tensor(columns, device=self.device, dtype=self.torch.long)

    def fk(self, values, spheres):
        torch = self.torch
        with torch.no_grad():
            if spheres and self.sphere_order is None:
                self.prepare_sphere_order()
            if not len(values):
                shape = (0, self.model.native.n_spheres(), 4) if spheres else (0, 4, 4)
                return np.empty(shape, dtype=np.float32)
            result = (self.sphere_tensor(values)[:, self.sphere_order] if spheres
                      else self.transforms(values)[self.eef_index])
            return result.cpu().numpy().copy()

    def ik(self, target_poses, *, retry_configs, num_retries, joint_limits, solver_options):
        torch, pk = self.torch, self.pk
        if not self.joint_names:
            raise ValueError('Published end effector has no active IK joints')
        targets = target_matrices(target_poses)
        if type(num_retries) is not int or num_retries < 1:
            raise ValueError('num_retries must be a positive integer')
        limits = self.limits if joint_limits is None else np.asarray(joint_limits, dtype=np.float64)
        if (limits.shape != self.limits.shape or not np.isfinite(limits).all()
                or np.any(limits[:, 0] > limits[:, 1])
                or np.any(limits[:, 0] < self.limits[:, 0]) or np.any(limits[:, 1] > self.limits[:, 1])):
            raise ValueError('joint_limits must be finite (A,2) bounds within published limits')
        seeds = None
        if retry_configs is not None:
            seeds = np.asarray(retry_configs, dtype=np.float64)
            if (seeds.ndim not in (2, 3) or seeds.shape[-1] != len(self.joint_names)
                    or seeds.shape[-2] == 0 or (seeds.ndim == 3 and seeds.shape[0] != len(targets))
                    or not np.isfinite(seeds).all()):
                raise ValueError('retry_configs must be finite (R,A) or (B,R,A) states with R > 0')
            # Accept float32 representations of decimal URDF boundaries.
            low = np.minimum(limits[:, 0], limits[:, 0].astype(np.float32))
            high = np.maximum(limits[:, 1], limits[:, 1].astype(np.float32))
            if np.any(seeds < low) or np.any(seeds > high):
                raise ValueError('retry_configs are outside joint limits')
            seeds = torch.tensor(seeds, device=self.device, dtype=torch.float32)
            num_retries = seeds.shape[-2]
        if solver_options is not None and not isinstance(solver_options, Mapping):
            raise TypeError('solver_options must be a mapping or None')
        options = dict(solver_options or {})
        allowed = {'max_iterations', 'pos_tolerance', 'rot_tolerance', 'lr', 'line_search',
                   'regularlization', 'lm_damping', 'position_weight', 'orientation_weight',
                   'debug', 'early_stopping_any_converged', 'early_stopping_no_improvement',
                   'early_stopping_no_improvement_patience', 'enforce_joint_limits',
                   'num_limit_refinement_iterations', 'clamp_to_limits', 'use_compile'}
        if set(options) - allowed:
            raise ValueError(f'Unsupported native solver options: {sorted(set(options) - allowed)}')
        for key in ('max_iterations', 'early_stopping_no_improvement_patience', 'num_limit_refinement_iterations'):
            if key in options and (type(options[key]) is not int or options[key] < 1):
                raise ValueError(f'{key} must be a positive integer')
        for key in ('pos_tolerance', 'rot_tolerance', 'lr', 'regularlization', 'lm_damping',
                    'position_weight', 'orientation_weight'):
            if key in options:
                value = options[key]
                positive = key in ('pos_tolerance', 'rot_tolerance', 'lr', 'regularlization')
                if not np.isscalar(value) or not np.isfinite(value) or (value <= 0 if positive else value < 0):
                    raise ValueError(f'Invalid {key}')
        if options.get('position_weight', 1) == options.get('orientation_weight', 1) == 0:
            raise ValueError('At least one task weight must be positive')
        if not len(targets):
            shape = (0, num_retries)
            return IKResult(self.joint_names, np.empty((*shape, len(self.joint_names)), np.float32),
                            np.empty(shape, bool), np.empty(shape, np.float32),
                            np.empty(shape, np.float32), 0, str(self.device))
        old_low, old_high = self.serial.low, self.serial.high
        with torch.no_grad():
            try:
                self.serial.low = torch.tensor(limits[:, 0], device=self.device, dtype=torch.float32)
                self.serial.high = torch.tensor(limits[:, 1], device=self.device, dtype=torch.float32)
                # The native solver supports per-target seeds in solve(); its
                # sampler hook also accepts them without the constructor's 2D check.
                sampling = ({'config_sampling_method': lambda count: seeds}
                            if seeds is not None and seeds.ndim == 3 else {})
                from collections import OrderedDict
                if not hasattr(self, '_solver_cache'): self._solver_cache = OrderedDict()
                key = (limits.tobytes(), tuple(sorted(options.items())))
                try: hash(key)
                except TypeError: key = None
                solver = self._solver_cache.get(key) if key is not None else None
                if solver is None:
                    solver = pk.PseudoInverseIK(self.serial,
                        retry_configs=None if sampling else seeds, num_retries=num_retries,
                        joint_limits=torch.stack((self.serial.low, self.serial.high), dim=1),
                        **sampling, **options)
                    if key is not None:
                        self._solver_cache[key] = solver
                        while len(self._solver_cache) > 4: self._solver_cache.popitem(last=False)
                else:
                    self._solver_cache.move_to_end(key)
                    solver.initial_config = (seeds if seeds is not None else
                        torch.rand(num_retries, len(self.joint_names), device=self.device) *
                        (self.serial.high - self.serial.low) + self.serial.low)
                    solver.num_retries = num_retries
                goals = pk.Transform3d(matrix=torch.tensor(targets, device=self.device, dtype=torch.float32),
                                       device=self.device)
                result = solver.solve(goals)
                return IKResult(self.joint_names, result.solutions.cpu().numpy().copy(),
                                result.converged.cpu().numpy().copy(), result.err_pos.cpu().numpy().copy(),
                                result.err_rot.cpu().numpy().copy(), int(result.iterations), str(self.device))
            finally:
                self.serial.low, self.serial.high = old_low, old_high
