"""Verified publication loading and robot creation."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import sysconfig
import threading

from .config import default_configs, discover, sha256
from .native_runtime import check_native_runtime

_IMPORT_LOCK = threading.RLock()


class RobotRegistry:
    """Load a verified native build matching this robot_configs snapshot."""

    def __init__(self, robot_configs=None, *, native_dir=None, robot_id=None, model_kind=None):
        self.root = Path(robot_configs).resolve() if robot_configs else default_configs()
        self.models = discover(self.root, robot_id=robot_id, model_kind=model_kind)
        self._model_kind = model_kind
        self._registries = {}
        robot_ids = {s.robot_id for s in self.models.values()}
        if len(robot_ids) > 1 and native_dir is None:
            # Each robot owns its published binding; adding one does not rebuild others.
            self.backend = self.native_dir = self.build_info = None
            return
        if native_dir is None:
            selected_id = next(iter(robot_ids))
            profile = json.loads((self.root / selected_id / 'robot_config.json').read_text())
            receipt = profile.get('python_bindings')
            if receipt:
                native_dir = (self.root / selected_id / receipt['directory']).resolve()
                if not native_dir.is_relative_to((self.root / selected_id).resolve()):
                    raise ValueError('Published Python binding must reside inside its robot directory')
                if sha256(native_dir / 'build.json') != receipt['build_manifest_sha256']:
                    raise ValueError('Published Python binding manifest hash mismatch')
        if native_dir is None:
            cache = self.root.parent / "runs/support/motion_planning/native"
            candidates = sorted(cache.glob("*/build.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            native_dir = next((p.parent for p in candidates if self._matches(json.loads(p.read_text()))), None)
            if native_dir is None:
                raise RuntimeError("No matching native build. Run: roboeden-robot build --robot-configs " + str(self.root))
        self.native_dir = Path(native_dir).resolve()
        manifest = json.loads((self.native_dir / "build.json").read_text())
        if not self._matches(manifest):
            raise ValueError("Native build is stale or has a different Python ABI; rebuild for these robot_configs")
        check_native_runtime(manifest.get('runtime_requirements'))
        extension = self.native_dir / manifest["extension"]
        if extension.parent != self.native_dir or sha256(extension) != manifest["extension_sha256"]:
            raise ValueError("Native extension hash/path mismatch")
        name = manifest["module_name"]
        with _IMPORT_LOCK:
            if name not in sys.modules:
                spec = importlib.util.spec_from_file_location(name, extension)
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                try:
                    spec.loader.exec_module(module)
                except BaseException:
                    sys.modules.pop(name, None)
                    raise
            self.backend = sys.modules[name]
        self.build_info = manifest

    def _matches(self, manifest):
        # Profile-only metadata (e.g. filter padding) never changes compiled geometry.
        published = {k: {**v, "hashes": {h: value for h, value in v["hashes"].items() if h != "profile"}}
                     for k, v in manifest.get("models", {}).items()}
        return (manifest.get("schema") == 1
                and manifest.get("python_abi") == sysconfig.get_config_var("SOABI")
                and all(published.get(k) == v.identity() for k, v in self.models.items()))

    def robot(self, robot_id: str = None, model_kind: str = "robot", *, camera_config=None) -> Robot:
        """Create an independent Robot with an optional in-directory camera profile."""
        if robot_id is None:
            from .selection import load_selection
            robot_id=load_selection().robot_id
        key = f"{robot_id}/{model_kind}"
        if key not in self.models:
            raise KeyError(f"Unknown published model {key}; available: {list(self.models)}")
        if self.backend is None:
            if robot_id not in self._registries:
                self._registries[robot_id] = RobotRegistry(self.root, robot_id=robot_id, model_kind=self._model_kind)
            return self._registries[robot_id].robot(robot_id, model_kind, camera_config=camera_config)
        from .model import Robot
        return Robot(self, self.models[key], camera_config=camera_config)
