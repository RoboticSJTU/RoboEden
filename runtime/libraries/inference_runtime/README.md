# RoboEden Local Persistent Inference

`roboeden-inference-runtime` 0.1.3 provides local Linux/Unix grasp workers for Python 3.11+. Importing starts no process and loads no weights.

Hosts own `connect_or_start("grasping", options=...)`, lifecycle, and private worker directories. Skills receive only `InferenceSession` through a session-private `InferenceGateway`; its operations are grasp generation and gripper geometry. Request and scene data remain separate across sessions.

See [API](docs/api.md) for deployment, lifecycle, data, and error contracts.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest runtime/libraries/inference_runtime/tests
```

Set `ROBOEDEN_TEST_GRASPGENX=1` for real CUDA/model tests in an installed GPU environment. Record unit and real-model acceptance separately.
