"""Allowlisted bridge wire format; no simulator handles, extras or task truth."""

from __future__ import annotations

import base64
from dataclasses import replace
import io
import socket

import numpy as np
from PIL import Image
from robot_interface import Observation, RGBDImage, RobotState

from roboeden_runtime.wire import send_message, receive_message


def configured_camera_observation(observation, camera_names):
    """Project a sensor observation onto the configured robot camera allowlist.

    Preserve every available configured camera (including environment-only
    sensors), all raw depth values, robot state and observation identity. Host
    evaluation/diagnostic views are not robot sensors and must not reach skills
    or product model input. The original host observation is never modified.
    """
    allowed = set(camera_names)
    images = [camera for camera in observation.images if camera.name in allowed]
    if not images:
        raise ValueError("No configured robot RGB-D camera is available")
    return replace(observation, images=images)


def png_bytes(rgb):
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return buffer.getvalue()


def observation_payload(observation, camera_names, *, binary=False):
    """Project only public fields, even if a backend has populated truth extras."""
    images = []
    for image in observation.images:
        if camera_names is not None and image.name not in camera_names:
            continue
        rgb = np.asarray(image.rgb)
        depth = np.asarray(image.depth, dtype="<f4")
        if rgb.dtype != np.uint8 or rgb.shape != (*depth.shape, 3):
            raise ValueError("Bridge must provide aligned uint8 RGB and floating depth")
        if depth.ndim != 2:
            raise ValueError("Depth must be a two-dimensional image")
        pixels = (
            dict(rgb_u8=rgb.tobytes(), depth_f32_le=depth.tobytes())
            if binary
            else dict(
                rgb_png=base64.b64encode(png_bytes(rgb)).decode(),
                depth_f32_le=base64.b64encode(depth.tobytes()).decode(),
            )
        )
        # Deliberately not **extras: custom backends may put task truth there.
        images.append(
            dict(
                name=image.name,
                width=depth.shape[1],
                height=depth.shape[0],
                **pixels,
                camera_axes="opencv",
                pixel_center_offset=float(image.extras.get("pixel_center_offset", 0.5)),
            )
        )
    state = observation.robot_state
    return dict(
        images=images,
        robot_state=dict(
            joint_names=list(state.joint_names),
            joint_positions=np.asarray(state.joint_positions).tolist(),
            joint_velocities=np.asarray(state.joint_velocities).tolist(),
            gripper_joint_positions=np.asarray(state.gripper_joint_positions).tolist(),
            gripper_position=float(state.gripper_position),
        ),
        step_index=int(observation.step_index),
        sim_time=float(observation.sim_time),
        robot_base_pose_world=np.asarray(observation.robot_base_pose_world).tolist(),
        robot_base_link=observation.robot_base_link,
    )


def _keys(value, expected):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError("Unexpected fields in public bridge record")


def _decode_image(value):
    """Decode one allowlisted RGB-D frame in either wire encoding."""
    binary = "rgb_u8" in value
    _keys(
        value,
        (
            "name",
            "width",
            "height",
            "rgb_u8" if binary else "rgb_png",
            "depth_f32_le",
            "camera_axes",
            "pixel_center_offset",
        ),
    )
    w, h = value["width"], value["height"]
    if type(w) is not int or type(h) is not int or min(w, h) < 1 or w * h > 4_194_304:
        raise ValueError("Invalid observation image dimensions")
    if binary:
        if (
            not isinstance(value["rgb_u8"], (bytes, memoryview))
            or not isinstance(value["depth_f32_le"], (bytes, memoryview))
            or len(value["rgb_u8"]) != w * h * 3
            or len(value["depth_f32_le"]) != w * h * 4
        ):
            raise ValueError("Invalid binary RGB-D size/type")
        rgb = np.frombuffer(value["rgb_u8"], dtype=np.uint8).reshape(h, w, 3).copy()
        depth = np.frombuffer(value["depth_f32_le"], dtype="<f4").reshape(h, w).copy()
    else:
        with Image.open(io.BytesIO(base64.b64decode(value["rgb_png"], validate=True))) as image:
            if image.size != (w, h) or image.mode != "RGB":
                raise ValueError("Invalid RGB image shape/mode")
            rgb = np.array(image)
        depth = (
            np.frombuffer(base64.b64decode(value["depth_f32_le"], validate=True), dtype="<f4")
            .reshape(h, w)
            .copy()
        )
    offset = value["pixel_center_offset"]
    if value["camera_axes"] != "opencv" or isinstance(offset, bool) or not 0 <= offset <= 1:
        raise ValueError("Invalid camera convention")
    return RGBDImage(
        value["name"],
        rgb,
        depth,
        dict(camera_axes="opencv", pixel_center_offset=offset, invalid_depth=0.0),
    )


def decode_observation(payload):
    """Reject extra fields rather than letting simulator truth reach the worker."""
    _keys(
        payload,
        (
            "images",
            "robot_state",
            "step_index",
            "sim_time",
            "robot_base_pose_world",
            "robot_base_link",
        ),
    )
    state = payload["robot_state"]
    _keys(
        state,
        (
            "joint_names",
            "joint_positions",
            "joint_velocities",
            "gripper_joint_positions",
            "gripper_position",
        ),
    )
    frames = [_decode_image(value) for value in payload["images"]]
    arrays = {
        key: np.asarray(state[key], dtype=float)
        for key in ("joint_positions", "joint_velocities", "gripper_joint_positions")
    }
    names = state["joint_names"]
    if (
        len(set(names)) != len(names)
        or arrays["joint_positions"].shape != (len(names),)
        or arrays["joint_velocities"].shape != (len(names),)
        or any(not np.isfinite(a).all() for a in arrays.values())
    ):
        raise ValueError("Invalid robot state")
    base = np.asarray(payload["robot_base_pose_world"], dtype=float)
    if base.shape != (4, 4) or not np.isfinite(base).all():
        raise ValueError("Invalid observed robot base pose")
    return Observation(
        frames,
        RobotState(
            tuple(names),
            arrays["joint_positions"],
            arrays["joint_velocities"],
            arrays["gripper_joint_positions"],
            float(state["gripper_position"]),
        ),
        payload["step_index"],
        payload["sim_time"],
        base,
        payload["robot_base_link"],
    )


class RobotSessionClient:
    """Remote proxy for RobotSession, including explicit simulated human assistance.

    Observation retains the simulator bridge type. Transport identity and episode
    status are added to extras; images contain every public camera.
    """

    def __init__(self, socket_path, token):
        self.socket_path, self._token = str(socket_path), token
        self._observation_id = None

    def _request(self, operation, **fields):
        from dataclasses import replace

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(1800 if operation == "execute_trajectory" else 60)
            connection.connect(self.socket_path)
            send_message(connection, dict(operation=operation, token=self._token, **fields))
            result = receive_message(connection)
        if not result.get("ok"):
            raise RuntimeError(result.get("error", "Robot session rejected request"))
        expected = ("ok", "observation_id", "observation", "truncated")
        _keys(result, expected + (("execution",) if operation != "get_observation" else ()))
        self._observation_id = result["observation_id"]
        observation = replace(
            decode_observation(result["observation"]),
            extras=dict(observation_id=self._observation_id, truncated=result["truncated"]),
        )
        return observation, result.get("execution")

    def get_observation(self):
        """Read all camera observations from the host session's last-step cache."""
        observation, _ = self._request("get_observation")
        return observation

    def execute_trajectory(self, positions):
        """Submit once; return execution progress and the final observation."""
        observation, receipt = self._request(
            "execute_trajectory",
            positions=np.asarray(positions, dtype=float).tolist(),
            expected_observation_id=self._observation_id,
        )
        return dict(receipt, observation=observation)

    def request_assistance(self, name):
        """Request a host-declared application capability; no arbitrary scene parameters."""
        observation, receipt = self._request(
            "request_assistance", name=name, expected_observation_id=self._observation_id,
        )
        return dict(receipt, observation=observation)
