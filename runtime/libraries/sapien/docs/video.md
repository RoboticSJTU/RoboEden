# Multiview scene recording

Applies to `roboeden-sapien` 0.2.0; public entry point `roboeden_sapien.SceneVideoRecorder`. The recorder observes a scene or consumes already rendered `CameraFrame` values without advancing geometry state or physics simulation.

## Dependencies and outputs

Use local FFmpeg with `libx264`, or install `imageio-ffmpeg` through `roboeden-sapien[video]`. System FFmpeg is searched first, followed by the optional dependency's binary; runtime does not download, compile, or import the physics engine.

Each camera produces an independent H.264 / `yuv420p` MP4 and a first-frame PNG. `manifest.json` records playback frame rate, frame count, per-frame scene times, camera intrinsics/extrinsics, and completion status. Video stores RGB only; lossless depth in metres can be saved separately from `CameraFrame.depth` or through the bridge's `OutputConfig`.

Vision skills should consume original `CameraFrame.rgb` / `depth` or the corresponding bridge RGB-D, not decoded lossy MP4 frames as acceptance inputs. Depth is optical-axis Z at the corresponding RGB-camera pixels, in metres; label the color-scale range when visualizing depth, and retain `float32` and the no-hit value 0 when saving numeric values. Video supports motion inspection but cannot alone prove that visual input or a skill has passed validation.

## Construction and closing

```text
SceneVideoRecorder(directory: str | Path, *, cameras: Sequence[str] | None = None,
                   fps: float = 12)
recorder.close() -> dict
recorder.manifest -> dict
```

| Parameter | Default | Contract |
|---|---|---|
| `directory` | Required | Output directory; must not exist or must be empty; missing parents are created and existing results are not overwritten |
| `cameras` | `None` | All cameras in the first frame, after which the camera set is fixed; an explicit list may select a subset of input cameras |
| `fps` | `12` | Finite positive fixed playback frame rate, in frames/second |

Camera names must be unique and match `[A-Za-z0-9][A-Za-z0-9_.-]*`; they are used directly as filenames. An explicit list must not be empty or a single string. Outputs are created at construction, and the encoder starts when the first frame is written.

Supports context management; exit closes all encoders and writes the manifest. `close()` is repeatable and returns an independent dictionary; `manifest` also returns a deep copy. With no frames, only an empty manifest is produced, not an MP4. `complete=True` means the encoder ended normally, not that the scene task succeeded. If user code raises an exception, cleanup saves `complete=False` and the original exception propagates.

Invalid arguments raise `TypeError` or `ValueError`; a nonempty output directory raises `FileExistsError`; missing encoders or encoding failures raise `RuntimeError`, and filesystem errors retain their original exception types. Failures after encoder startup preserve an incomplete manifest and generated media for diagnosis; use a new directory for a rerun. Frames cannot be appended after close or failure.

## Capturing and reusing frames

```text
recorder.capture(scene) -> dict[str, CameraFrame]
recorder.write(frames: Mapping[str, CameraFrame], *, sim_time: float | None = None) -> None
```

`capture` accepts a shared scene interface providing `capture_observation(cameras)` and `get_scene_state()`, including `roboeden_sapien.Scene` and `backend.scene`. It renders selected cameras once, reads `get_scene_state()['sim_time']`, appends RGB, and returns the original RGB-D frames from this capture. It neither calls `step` nor changes cameras or objects.

`write` directly reuses captured frames to avoid duplicate rendering. Each value must be a shared `roboeden_sapien.CameraFrame`:

- `rgb`: `uint8 [H,W,3]`, RGB order, positive even width and height; each camera's dimensions stay constant throughout its video.
- `K`: finite `3×3` camera intrinsics, in pixels.
- `T_world_camera`: finite `4×4` camera-to-world transform, lengths in metres; OpenCV right/down/forward axes.
- `depth`, `segmentation`: not encoded into MP4; still available in the return value of `capture`.

Cameras may move; intrinsics/extrinsics are saved per frame. The recorder checks calibration array dimensions and finite values only, without revalidating physical calibration. Invalid input raises before the current frame is appended; existing frames remain, and callers can correct the input and continue.

`sim_time` is a nonnegative, finite, nondecreasing time in seconds; equal values are allowed, and `None` is saved as JSON `null`. Frame `i` has fixed playback time `i / fps`, and playback duration is `frame_count / fps`. No interpolation, frame insertion, or action-speed adjustment is performed from scene time. To play at scene speed, match the sampling frequency to `fps`. Repeated timestamps mean additional playback frames at the same scene state, not advancement of the scene.

## Multiview recording and the bridge

Panoramic, side, and close-up views all use the shared `CameraConfig`. The recorder does not restrict view types; the scene itself limits the camera count. Videos share the same sampling sequence, with each camera encoded independently.

Robot actions advance through `bridge.step`; the recorder only captures. `write` can reuse one rendering result for video and validation, avoiding duplicate computation.

In a direct scene, the same frame can be reused for video and other results:

```python
from roboeden_sapien import CameraConfig, ObjectConfig, Scene, SceneConfig, SceneVideoRecorder

with Scene(SceneConfig(ground=False)) as scene:
    pose = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]]
    scene.add_object(ObjectConfig(name="box", T_world_object=pose))
    scene.add_camera(CameraConfig(name="front", width=160, height=120))
    with SceneVideoRecorder("runs/support/sapien/direct_video", cameras=["front"], fps=12) as recorder:
        for _ in range(12):
            scene.step_simulation(20)
            frames = scene.capture_observation(["front"])
            recorder.write(frames, sim_time=scene.get_scene_state()["sim_time"])
            depth_m = frames["front"].depth
```

## Rendering and validation scope

RGB-D comes from actual meshes, materials, and calibrated cameras in native SAPIEN scenes; its depth describes ideal surfaces rather than real sensor readings. Video helps inspect occlusion, contact, and action ordering; physical success still requires an independent goal assessment. Successful video playback does not imply task completion.
