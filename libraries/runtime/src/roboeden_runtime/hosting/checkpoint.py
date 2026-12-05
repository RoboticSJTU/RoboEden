"""Private SAPIEN checkpoints. No reset, prefix replay, or product tool access."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import socket
import tempfile
import uuid

import numpy as np

from .._io import atomic_json, canonical
from ..wire import receive_message, send_message
from .session import default_session_file, exclusive, read_session

SCHEMA_VERSION = 3


def tree_manifest(path, *, source=False, contained_links=False):
    """Content identities, not absolute paths or modification times."""
    path = Path(path).resolve()
    files = {}
    for p in sorted(path.rglob("*")):
        if "__pycache__" in p.parts or (source and p.suffix != ".py"):
            continue
        if p.is_symlink() and not source:
            if not contained_links or Path(os.readlink(p)).is_absolute():
                raise ValueError(f"checkpoint_symlink_not_supported:{p}")
            try:
                target = p.resolve(strict=True)
            except (OSError, RuntimeError) as error:
                raise ValueError(f"checkpoint_symlink_not_supported:{p}") from error
            if not target.is_relative_to(path):
                raise ValueError(f"checkpoint_symlink_not_supported:{p}")
            # Resource links may only name another file/directory in this same
            # manifest. The target contents are independently hashed below.
            files[str(p.relative_to(path))] = hashlib.sha256(
                b'resource-link\0' + os.readlink(p).encode()).hexdigest()
            continue
        if p.is_file():
            files[str(p.relative_to(path))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return files


def resource_binding(runtime, scene_package):
    """Self-contained identity for same-host and exact-build restart recovery."""
    sources = {}
    for name in ("roboeden_runtime", "roboeden_simulator_bridge", "roboeden_sapien",
                 "robot_interface"):
        spec = importlib.util.find_spec(name)
        sources[name] = tree_manifest(Path(spec.origin).parent, source=True)
    return dict(
        scene=tree_manifest(scene_package, contained_links=True),
        robot=tree_manifest(runtime.robot_dir, contained_links=True),
        configs={name: hashlib.sha256(path.read_bytes()).hexdigest()
                 for name, path in (("agent", runtime.path), ("packages", runtime.package_config))},
        sources=sources,
        versions={name: importlib.metadata.version(name) for name in ("sapien", "numpy", "scipy")},
    )


def compare_state(expected, actual, path="state"):
    """Readback validation: strict shape/keys, numerical tolerance for native floats."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or expected.keys() != actual.keys():
            raise ValueError(f"checkpoint_state_keys_mismatch:{path}")
        for key in expected:
            compare_state(expected[key], actual[key], f"{path}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise ValueError(f"checkpoint_state_shape_mismatch:{path}")
        for i, (x, y) in enumerate(zip(expected, actual)):
            compare_state(x, y, f"{path}[{i}]")
    elif isinstance(expected, float):
        if not np.isclose(expected, actual, atol=1e-6, rtol=1e-6):
            raise ValueError(f"checkpoint_state_readback_mismatch:{path}")
    elif type(expected) is not type(actual) or expected != actual:
        raise ValueError(f"checkpoint_state_readback_mismatch:{path}")


class Checkpoints:
    def __init__(self, backend, session, bridge_host, output, *, binding):
        self.backend, self.session, self.host = backend, session, bridge_host
        self.output, self.binding = Path(output), binding
        self.directory = self.output / "checkpoints"
        self.directory.mkdir(exist_ok=False)
        self.parent = None

    @contextmanager
    def quiescent(self):
        # Host-thread serialization excludes trajectories. The launcher lock also
        # excludes controllers holding in-memory perception/attachment state.
        with exclusive(self.output / "control/.controller.lock",
                       "checkpoint_requires_disconnected_controller"):
            yield

    def _path(self, name):
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            raise ValueError("invalid_checkpoint_name")
        path = self.directory / name
        if path.is_symlink():
            raise ValueError("checkpoint_symlink_not_supported")
        return path

    def _event(self, operation, **fields):
        with (self.output / "checkpoint_events.jsonl").open("ab") as stream:
            stream.write(canonical(dict(operation=operation,
                time=datetime.now(timezone.utc).isoformat(), **fields)) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _topology(self):
        import sapien
        scene = self.backend._scene
        external = [(e.name, type(c).__name__) for e in scene.entities for c in e.components
                    if isinstance(c, sapien.physx.PhysxJointComponent)]
        if external:
            raise RuntimeError('external_constraints_not_supported:' + repr(external))
        return dict(entities=[(e.per_scene_id, e.name, [type(c).__name__ for c in e.components])
                              for e in scene.entities],
                    articulations={n: [j.name for j in v['robot'].get_active_joints()]
                                   for n, v in self.backend._world._robots.items()})

    def state(self):
        b = self.backend
        arts = {}
        for name, entry in b._world._robots.items():
            art = entry['robot']
            arts[name] = dict(root=art.get_root_pose().to_transformation_matrix().tolist(),
                root_linear=art.get_root_linear_velocity().tolist(),
                root_angular=art.get_root_angular_velocity().tolist(),
                qpos=art.get_qpos().tolist(), qvel=art.get_qvel().tolist(),
                qf=art.get_qf().tolist(),
                drives=[dict(target=j.get_drive_target().tolist(),
                    velocity=j.get_drive_velocity_target().tolist(), stiffness=j.stiffness,
                    damping=j.damping, force_limit=j.force_limit, mode=j.drive_mode,
                    friction=j.friction, max_velocity=j.max_velocity)
                    for j in art.get_active_joints()])
        import sapien
        actors = {}
        for name, actor in b._world._actors.items():
            body = actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
            actors[name] = dict(pose=actor.pose.to_transformation_matrix().tolist(),
                linear=None if body is None else body.linear_velocity.tolist(),
                angular=None if body is None else body.angular_velocity.tolist())
        return dict(articulations=arts, actors=actors, arm_target=b._arm_target.tolist(),
                    gripper_hold=b._gripper_hold.state(),
                    step_index=b._step_index, done=b._done, world_ticks=b._world._ticks)

    def save(self, name):
        destination = self._path(name)
        with self.quiescent():
            if self.host.recovery_error:
                raise RuntimeError("checkpoint_restore_required")
            if destination.exists():
                raise FileExistsError("checkpoint_already_exists:" + name)
            with tempfile.TemporaryDirectory(prefix=".save-", dir=self.directory) as temporary:
                stage = Path(temporary) / "snapshot"
                stage.mkdir()
                topology, state = self._topology(), self.state()
                (stage / "physics.bin").write_bytes(self.backend._scene.physx_system.pack())
                memory = self.output / "control/memory"
                if memory.exists():
                    tree_manifest(memory)  # reject links before copying
                    shutil.copytree(memory, stage / "memory")
                data = dict(schema_version=SCHEMA_VERSION, checkpoint=name, parent=self.parent,
                    state_id=uuid.uuid4().hex, created_at=datetime.now(timezone.utc).isoformat(),
                    observation_id=self.host._snapshot()["observation_id"],
                    binding=self.binding, topology=topology, state=state,
                    truncated=self.host.truncated)
                atomic_json(stage / "checkpoint.json", data)
                atomic_json(stage / "manifest.json", tree_manifest(stage))
                stage.rename(destination)
            self.parent = name
            result = dict(checkpoint=name, state_id=data["state_id"],
                observation_id=data["observation_id"], path=str(destination))
            self._event("save", **result)
            return result

    def list(self):
        result = []
        for path in sorted(self.directory.iterdir()):
            if path.name.startswith(".") or not path.is_dir() or path.is_symlink():
                continue
            data = json.loads((path / "checkpoint.json").read_text())
            result.append(dict(checkpoint=path.name, **{key: data[key] for key in
                           ("parent", "created_at", "state_id", "observation_id")}))
        return result

    def _read(self, source):
        # Only trusted locally generated native snapshots; no pickle/deserialization.
        manifest = tree_manifest(source)
        manifest.pop("manifest.json", None)
        if manifest != json.loads((source / "manifest.json").read_text()):
            raise ValueError("checkpoint_integrity_mismatch")
        data = json.loads((source / "checkpoint.json").read_text())
        if data["schema_version"] != SCHEMA_VERSION:
            raise ValueError("checkpoint_schema_mismatch")
        if data["binding"] != self.binding:
            raise ValueError("checkpoint_resource_or_engine_mismatch")
        if data["topology"] != json.loads(json.dumps(self._topology())):
            raise ValueError("checkpoint_topology_mismatch")
        # Validate the complete state structure before any native mutation.
        def shape(value):
            if isinstance(value, dict):
                return {k: shape(v) for k, v in value.items()}
            if isinstance(value, list):
                return [shape(v) for v in value]
            return type(value).__name__
        if shape(data["state"]) != shape(self.state()):
            raise ValueError("checkpoint_state_schema_mismatch")
        self.backend._gripper_hold.validate_state(data["state"]["gripper_hold"])
        canonical(data)  # reject NaN/Infinity
        memory = source / "memory/scene_memory.json"
        if memory.exists():
            value = json.loads(memory.read_text())
            if value.get("schema_version") != 2:
                raise ValueError("checkpoint_memory_schema_mismatch")
            if value.get("held") and not (source / "memory/held.npz").is_file():
                raise ValueError("checkpoint_held_geometry_missing")
        return data, (source / "physics.bin").read_bytes()

    def _apply(self, state, packed):
        b = self.backend
        b._scene.physx_system.unpack(packed)
        import sapien
        for n, a in state['actors'].items():
            actor = b._world._actors[n]
            actor.set_pose(b._pose(a['pose']))
            body = actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
            if body is not None:
                body.set_linear_velocity(a['linear']); body.set_angular_velocity(a['angular'])
        for n, a in state['articulations'].items():
            art = b._world._robots[n]['robot']
            art.set_root_pose(b._pose(a['root']))
            art.set_root_linear_velocity(a['root_linear'])
            art.set_root_angular_velocity(a['root_angular'])
            art.set_qpos(a['qpos']); art.set_qvel(a['qvel']); art.set_qf(a['qf'])
            for joint, drive in zip(art.get_active_joints(), a['drives']):
                joint.set_drive_property(drive['stiffness'], drive['damping'],
                                         drive['force_limit'], drive['mode'])
                joint.set_friction(drive['friction'])
                joint.max_velocity = drive['max_velocity']
                joint.set_drive_target(np.asarray(drive['target'], dtype=np.float32))
                joint.set_drive_velocity_target(np.asarray(drive['velocity'], dtype=np.float32))
        b._arm_target = np.asarray(state['arm_target'])
        b._gripper_hold.restore(state['gripper_hold'])
        b._step_index, b._done, b._world._ticks = state['step_index'], state['done'], state['world_ticks']

    def restore(self, name):
        source = self._path(name)
        with self.quiescent():
            data, packed = self._read(source)
            old_id = f"{self.host.episode}:{self.host.applied_steps}"
            with tempfile.TemporaryDirectory(prefix=".restore-", dir=self.directory) as temporary:
                stage = Path(temporary) / "memory"
                if (source / "memory").exists():
                    shutil.copytree(source / "memory", stage)
                # Until EVERY native/render/memory operation succeeds, block both
                # observations and actions; a fresh epoch invalidates outstanding plans.
                self.host.episode = uuid.uuid4().hex
                self.host.recovery_error = "checkpoint_restore_incomplete"
                self.host._cached_snapshot = self.host._cached_wire = None
                self.host.truncated = True
                try:
                    self._apply(data["state"], packed)
                    compare_state(data["state"], self.state())
                    b = self.backend
                    b._observation = b._capture()
                    self.session._observation = b.get_observation()
                    self.host.applied_steps = b._step_index
                    new_id = f"{self.host.episode}:{self.host.applied_steps}"
                    path = stage / "scene_memory.json"
                    if path.exists():
                        memory = json.loads(path.read_text())
                        memory.update(last_id=new_id, last_step=b._step_index,
                            valid=False, invalid_reason="checkpoint_restored_reobserve",
                            planned_eef=None, planned_joints=None)
                        atomic_json(path, memory)
                    live = self.output / "control/memory"
                    if live.exists():
                        live.rename(Path(temporary) / "previous_memory")
                    if stage.exists():
                        stage.rename(live)
                    self.host.truncated = data["truncated"]
                    self.host._snapshot()  # build and validate fresh public payload
                    result = dict(checkpoint=name, restored_from_state_id=data["state_id"],
                        old_observation_id=old_id, observation_id=new_id,
                        step_index=b._step_index, controller_reconnect_required=True)
                    self._event("restore", **result)
                except BaseException as error:
                    self.host._cached_snapshot = self.host._cached_wire = None
                    self.host.truncated = True
                    self.host.recovery_error = "checkpoint_restore_failed"
                    self._event("restore_failed", checkpoint=name, error=repr(error))
                    raise
                self.host.recovery_error = None
                self.parent = name
                return result

    def import_snapshot(self, source):
        """Startup only: exact resource/engine/source/topology identity is required."""
        source = Path(source).expanduser().resolve(strict=True)
        with self.quiescent():
            self._read(source)
            destination = self._path("resumed")
            if destination.exists():
                raise FileExistsError("checkpoint_already_exists:resumed")
            shutil.copytree(source, destination)
        # Restore uses the same readback, freshness and failure guards as local recovery.
        result = self.restore("resumed")
        self._event("import", source=str(source), **result)
        return result


class CheckpointHost:
    """Private Unix socket outside the filesystem mounted into skill workers."""
    def __init__(self, manager, path):
        self.manager, self.path = manager, Path(path)
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.socket.bind(str(self.path))
        os.chmod(self.path, 0o600)
        self.socket.listen(1)
        self.socket.settimeout(0.01)

    def handle(self, request):
        if not isinstance(request, dict):
            raise ValueError("invalid_checkpoint_request")
        operation = request.get("operation")
        if operation == "list" and set(request) == {"operation"}:
            return self.manager.list()
        if operation in ("save", "restore") and set(request) == {"operation", "name"}:
            return getattr(self.manager, operation)(request["name"])
        raise ValueError("invalid_checkpoint_request")

    def poll(self):
        try:
            connection, _ = self.socket.accept()
        except socket.timeout:
            return
        with connection:
            connection.settimeout(5)
            try:
                response = dict(ok=True, result=self.handle(receive_message(connection)))
            except Exception as error:
                response = dict(ok=False, error=f"{type(error).__name__}:{error}")
            try:
                send_message(connection, response)
            except OSError:
                pass  # a disconnected CLI must not kill the simulation host

    def close(self):
        self.socket.close()
        self.path.unlink(missing_ok=True)


def request_checkpoint(session_file, operation, name=None):
    """Developer client. A timeout has unknown outcome: inspect before retrying."""
    data = read_session(Path(session_file).expanduser())
    if "checkpoint_socket" not in data:
        raise RuntimeError("checkpoint_unavailable_restart_updated_host")
    request = dict(operation=operation)
    if name is not None:
        request["name"] = name
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(120)
        connection.connect(data["checkpoint_socket"])
        send_message(connection, request)
        response = receive_message(connection)
    if not response["ok"]:
        raise RuntimeError(response["error"])
    return response["result"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-file", type=Path, default=default_session_file())
    parser.add_argument("operation", choices=["save", "list", "restore"])
    parser.add_argument("name", nargs="?")
    args = parser.parse_args()
    if (args.operation == "list") != (args.name is None):
        parser.error("save/restore require a name; list takes no name")
    try:
        result = request_checkpoint(args.session_file, args.operation, args.name)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(json.dumps(dict(ok=False, error=str(error))))
        raise SystemExit(1)
    print(json.dumps(dict(ok=True, result=result)))


if __name__ == "__main__":
    main()
