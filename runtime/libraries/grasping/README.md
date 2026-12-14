# RoboEden Grasping

`roboeden-grasping` 0.2.2, Python ≥3.11, import name `roboeden_grasping`. Takes one aligned RGB-D image and target mask, returning parallel-jaw grasp candidates and scores in the camera frame. It generates candidates, not segmentation, whole-robot IK, planning, or action execution.

## Installation and Prerequisites

See the shared [Installation Guide](../../../docs/installation.md) for environment preparation. Requires Linux x86_64 / AVX2/FMA, CUDA, matching robot/gripper configuration, and precompiled libraries. The network fallback also needs local GraspGenX source and weights. No CPU generation fallback or automatic downloads/compilation for missing resources. See [Environment and External Resources](docs/development.md#environment-and-external-resources) for details.

Install from the repository root in an environment with dependencies prepared:

```bash
python -m pip install --no-deps --no-build-isolation -e runtime/libraries/grasping
```

## Complete Example

Run from the repository root with the package's RGB-D fixture. In actual use, replace arrays and capture-time poses with camera observations and calibration/FK results.
The fixture's K, reference candidates, and expected results do not participate in generation.

```python
from pathlib import Path
import numpy as np
from roboeden_grasping import GraspGenerator

generator = GraspGenerator()  # Read the profile selected by repository runtime/robot.toml.
with np.load('runtime/libraries/grasping/examples/fixtures/fr3_red_block.npz') as data:
    # This supplied fixture belongs to FR3; other selections require matching captures.
    poses, scores = generator.generate(
        data['rgb'], data['mask'], 'wrist',
        depth=data['depth'],
        T_world_camera=data['T_world_camera'],
        T_world_root=data['T_world_root'],
        joints=data['observed_joints'],
    )
    print(poses.shape, scores.shape)  # NumPy float32: (N,4,4), (N,)
    if not len(poses):
        print(generator.diagnostics.get('reason', 'No feasible grasp'))
    figure = generator.visualize(poses, scores, depth=data['depth'], camera_name='wrist')
    output = Path('runs/validation/roboeden-grasping-example.html')
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(output, include_plotlyjs=True)
```

Runnable entry point for the same workflow: [examples/rgbd.py](examples/rgbd.py).

`generate(..., max_candidates=6144, max_anchors=384, roll_samples=16)` can override this call's geometric-candidate budget, anchor limit, and rotation samples per contact pair, respectively. Each parameter is independent; omission or `None` uses its corresponding `[grasping]` configuration value. Network sampling still uses `[grasping_network].proposal_count`; final count depends on filtering and deduplication.

```bash
python runtime/libraries/grasping/examples/rgbd.py --robot-selection runtime/robot.toml --output runs/validation/roboeden-grasping-example.html
```

## Usage Boundaries

- Lengths are in meters; output poses are `T_camera_gripper_root`, referring to the gripper root rather than finger pads or whole-robot EEF. Input extrinsics and joints must belong to the same capture.
- By default, geometry runs first; empty candidates trigger visible-backing-plane inference and then the network. Returned candidates pass checks within the sampling budget; scores are not grasp-success probabilities.
- Empty arrays mean no candidates were found in this call. Resource/input errors raise exceptions. Point-cloud and discrete collision checks do not prove unseen-surface safety, whole-robot reachability, or physical grasp stability.

## Contact ranking

The two sides are evaluated separately. The weaker friction reserve and the
distance of first contacts behind the usable fingertip matter; gravity/center
of mass does not rank poses. Thin parts and incomplete second views are not
rejected by a blanket area cutoff. The collision model, candidate budget and
camera-frame output contract are unchanged.

The following optional table belongs in the active package-config TOML.
Omitting it uses these defaults. Set `weak_contact_penalty = 0.0` to test
bilateral contact/seating without the extra soft penalty. A new physical
checkpoint may be required if a deployment hashes its configuration.

```toml
[grasping_contact]
tip_only_cells = 1.0
shallow_halfpads = 0.75
weak_contact_penalty = 0.25
```

## Detailed Documentation

| Topic | Document |
|---|---|
| Methods, parameters, frames, returns, and errors | [API Reference](docs/api.md) |
| Candidate strategies, support planes, depth, and collision semantics | [Algorithm Guide](docs/algorithm.md) |
| Configuration, resources, build, source, and tests | [Development Guide](docs/development.md) |
| Reuse loaded models across processes | [Persistent Inference Service](../inference_runtime/README.md) |
