"""Latest perception and an explicitly estimated held-object transform."""

import json
import os
from pathlib import Path
import numpy as np


def key(prompt):
    return " ".join(prompt.split()).casefold()


class SceneMemory:
    def __init__(self, directory, *, scope):
        self.directory = Path(directory)
        self.path = self.directory / "scene_memory.json"
        self.scope = scope
        self.state = json.loads(self.path.read_text()) if self.path.exists() else None
        if self.state and (
            self.state.get("schema_version") != 2 or self.state.get("scope") != scope
        ):
            raise ValueError(
                "Incompatible memory; use a new output directory and observe the robot"
            )

    def flush(self):
        if self.state is None:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.state))
        os.replace(temporary, self.path)

    def clear(self, reason):
        if self.state:
            self.state.update(valid=False, invalid_reason=reason)
            if self.state.get("held"):
                self.state["holding_estimate"] = "uncertain"
            self.flush()

    def forget_held(self, robot=None):
        """Discard held geometry internally, without commanding motion."""
        if self.state:
            self.state.update(
                held=None,
                holding_estimate=None,
                gripper_action=None,
                valid=False,
                invalid_reason="holding_estimate_discarded",
                planned_eef=None,
                planned_joints=None,
            )
            self.flush()
        (self.directory / "held.npz").unlink(missing_ok=True)
        if robot is not None:
            robot.clear_attachment()

    def synchronize(self, observation_id, step_index, T_world_root):
        if not self.state:
            self.state = dict(
                schema_version=2,
                scope=self.scope,
                valid=False,
                last_id=observation_id,
                last_step=int(step_index),
                T_world_root=np.asarray(T_world_root).tolist(),
                objects={},
                held=None,
                holding_estimate=None,
                release=None,
                gripper_action=None,
                planned_eef=None,
                planned_joints=None,
            )
            self.flush()
            return
        if step_index < self.state["last_step"]:
            self.state.pop("container_rims", None)
            self.state["held"] = None
            self.state["gripper_action"] = None
            self.state["holding_estimate"] = "unknown_after_reset"
            (self.directory / "held.npz").unlink(missing_ok=True)
        if self.state["last_id"] != observation_id or not np.allclose(
            self.state["T_world_root"], T_world_root
        ):
            self.clear("observation_changed")

    def record_observation(self, snapshot, objects, step_index):
        self.synchronize(snapshot.observation_id, step_index, snapshot.T_world_root)
        self.state.pop("invalid_reason", None)
        self.state.update(
            valid=True,
            last_id=snapshot.observation_id,
            last_step=int(step_index),
            T_world_root=snapshot.T_world_root.tolist(),
            objects={
                key(prompt): dict(prompt=prompt, point_count=int(count))
                for prompt, count in objects.items()
            },
        )
        self.flush()

    def previous_rims(self, observation_id, T_world_root):
        """Return earlier empty openings in the current root frame, within this episode."""
        episode = observation_id.rsplit(":", 1)[0]
        frame = np.asarray(T_world_root)
        return [
            dict(center_root=(np.asarray(r["center_world"]) - frame[:3, 3]) @ frame[:3, :3],
                 radius_m=r["radius_m"])
            for r in (self.state or {}).get("container_rims", [])
            if r.get("episode") == episode
        ]

    def remember_empty_rim(self, observation_id, T_world_root, center_root, radius):
        """Keep only a recent geometric observation per location, independent of text labels."""
        episode = observation_id.rsplit(":", 1)[0]
        frame = np.asarray(T_world_root)
        center = frame[:3, :3] @ center_root + frame[:3, 3]
        rims = [r for r in self.state.get("container_rims", []) if r["episode"] == episode
                and np.linalg.norm(center - r["center_world"]) > .5 * radius]
        rims.append(dict(episode=episode, observation_id=observation_id, center_world=center.tolist(),
                         radius_m=float(radius)))
        self.state["container_rims"] = rims
        self.flush()

    def bind_held(
        self,
        target,
        points,
        attachment,
        T_root_eef,
        *,
        extent_points=None,
        support_normal=None,
        estimate="assumed_after_close",
    ):
        if self.state is None:
            raise ValueError("Initialize observation memory before binding a held-object estimate")
        inverse = np.linalg.inv(T_root_eef)
        extent = points if extent_points is None else extent_points
        normal = np.array([0.0, 0.0, 1.0]) if support_normal is None else np.asarray(support_normal)
        np.savez(
            self.directory / "held.npz",
            points_eef=points @ inverse[:3, :3].T + inverse[:3, 3],
            extent_eef=extent @ inverse[:3, :3].T + inverse[:3, 3],
            normal_eef=inverse[:3, :3] @ normal,
            spheres=attachment["spheres"],
            T_eef_object=attachment["T_eef_object"],
        )
        self.state.update(held=key(target), holding_estimate=estimate, release=None)
        self.flush()

    def payload(self, T_root_eef):
        """Propagate estimated local geometry at the supplied current EEF pose."""
        if not self.state or not self.state.get("held"):
            raise ValueError("No held-object estimate for this placement")
        T_root_eef = np.asarray(T_root_eef)
        with np.load(self.directory / "held.npz", allow_pickle=False) as data:

            def transform(points):
                return points @ T_root_eef[:3, :3].T + T_root_eef[:3, 3]

            return dict(
                target_prompt=self.state["held"],
                T_root_eef=T_root_eef,
                object_points=transform(data["points_eef"]),
                support_points=transform(data["extent_eef"]),
                support_normal=T_root_eef[:3, :3] @ data["normal_eef"],
                attachment={k: data[k] for k in ("spheres", "T_eef_object")},
                evidence=dict(
                    holding=self.state["holding_estimate"],
                    geometry="observed_surface_with_estimated_extent",
                ),
            )

    def release(self, *, observation_id, step_index, measured_opening):
        if not self.state:
            return
        self.state.update(
            held=None,
            holding_estimate=None,
            valid=False,
            last_id=observation_id,
            last_step=int(step_index),
            invalid_reason="object_released",
            release=dict(
                status="opening_commands_acknowledged", measured_opening=float(measured_opening)
            ),
        )
        self.flush()
        (self.directory / "held.npz").unlink(missing_ok=True)

    def summary(self, *, observation_id, step_index, T_world_root):
        state = self.state or {}
        current = bool(
            state.get("valid")
            and state.get("last_id") == observation_id
            and np.allclose(state["T_world_root"], T_world_root)
        )
        reset = bool(state and step_index < state["last_step"])
        changed = bool(
            state
            and (
                state.get("last_id") != observation_id
                or not np.allclose(state["T_world_root"], T_world_root)
            )
        )
        holding = "uncertain" if changed and state.get("held") else state.get("holding_estimate")
        return dict(
            observation_id=observation_id,
            perception_current=current and not reset,
            objects=list(state.get("objects", {}).values()),
            held=None if reset else state.get("held"),
            holding_estimate="unknown_after_reset" if reset else holding,
            release=None if reset else state.get("release"),
            gripper_action=None if reset else state.get("gripper_action"),
        )
