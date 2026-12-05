"""Real CUDA/weights integration, selected by ROBOEDEN_TEST_SAM3=1."""
import os
import tomllib
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from roboeden_segmentation import initialize, segment, segment_instances
from roboeden_segmentation import api


pytestmark = [pytest.mark.sam3, pytest.mark.skipif(
    os.environ.get('ROBOEDEN_TEST_SAM3') != '1', reason='set ROBOEDEN_TEST_SAM3=1 for CUDA model integration')]


@pytest.fixture(autouse=True)
def restore_upstream_precision():
    # The independent native oracle imports SAM outside our guarded initializer.
    # Its import-time TF32 policy must not leak into later FK/grasp tests.
    matmul = torch.backends.cuda.matmul.allow_tf32
    cudnn = torch.backends.cudnn.allow_tf32
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = cudnn


def test_native_prompt_box_empty_and_model_reuse(monkeypatch):
    from sam3 import model_builder
    from sam3.model.sam3_image_processor import Sam3Processor

    build = model_builder.build_sam3_image_model
    calls = []

    def counted(**kwargs):
        calls.append(kwargs)
        return build(**kwargs)

    monkeypatch.setattr(model_builder, 'build_sam3_image_model', counted)
    config = Path(__file__).resolve().parents[2] / 'config.toml'
    initialize(config_path=config)
    runtime = api._runtime
    initialize(config_path=config)
    assert len(calls) == 1
    assert next(runtime.processor.model.parameters()).device == torch.device('cuda:0')
    rgb = np.array(Image.open(Path(__file__).parent / 'fixtures/blue_cube.png').convert('RGB').resize((384, 256)))
    before = rgb.copy()
    native = Sam3Processor(runtime.processor.model, device='cuda:0',
        confidence_threshold=tomllib.loads(config.read_text())['segmentation']['confidence_threshold'])

    # Independent use of the upstream processor, including a non-square image.
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        state = native.set_image(Image.fromarray(rgb))
        expected = native.set_text_prompt(prompt='blue cube', state=state)
        assert expected['scores'].numel() > 0
        expected_mask = expected['masks'][expected['scores'].argmax()].reshape(rgb.shape[:2]).cpu().numpy().copy()
    result = segment(rgb, 'blue cube')
    np.testing.assert_array_equal(result, expected_mask)
    assert result.dtype == np.bool_ and result.flags.owndata and result.any()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        # A tight positive exemplar around the cube, with a known conversion.
        expected = native.add_geometric_prompt(box=[.43, .47, .08, .12], label=True, state=state)
        assert expected['scores'].numel() > 0
        expected_box_mask = expected['masks'][expected['scores'].argmax()].reshape(rgb.shape[:2]).cpu().numpy().copy()
        expected_hint_masks = expected['masks'][:, 0].cpu().numpy().copy()
        expected_hint_scores = expected['scores'].float().cpu().numpy().copy()
    hinted = segment(rgb, 'blue cube', box_xyxy=(.39, .41, .47, .53))
    np.testing.assert_array_equal(hinted, expected_box_mask)
    assert hinted.any()
    depth = np.full(rgb.shape[:2], .4, dtype=np.float32)
    selected = np.flatnonzero(result)
    depth.flat[selected[:7]] = 4.206
    depth.flat[selected[7]] = np.nan
    filtered = segment(rgb, 'blue cube', depth=depth)
    expected_filtered = result & np.isfinite(depth) & (depth > 0) & (depth <= .65)
    np.testing.assert_array_equal(filtered, expected_filtered)
    assert int(result.sum())-int(filtered.sum()) == 8
    assert not segment(rgb, 'blue cube', confidence_threshold=1).any()
    np.testing.assert_array_equal(segment(rgb, 'blue cube'), result)
    np.testing.assert_array_equal(rgb, before)
    assert api._runtime is runtime and len(calls) == 1

    # Two actual rendered views form a deterministic multi-instance RGB input.
    # This is a composite fixture, not a newly simulated two-object scene.
    multi_rgb = np.concatenate((rgb, rgb[:, ::-1]), axis=1)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        multi_state = native.set_image(Image.fromarray(multi_rgb))
        expected = native.set_text_prompt(prompt='blue cube', state=multi_state)
        expected_masks = expected['masks'][:, 0].cpu().numpy().copy()
        expected_scores = expected['scores'].float().cpu().numpy().copy()
    assert len(expected_scores) >= 2, 'Multi-instance fixture must exercise multiple native detections'
    instances = segment_instances(multi_rgb, 'blue cube')
    np.testing.assert_array_equal(instances.masks, expected_masks)
    np.testing.assert_array_equal(instances.scores, expected_scores)
    expected_boxes = []
    for mask in expected_masks:
        yy, xx = np.nonzero(mask)
        expected_boxes.append([xx.min(), yy.min(), xx.max()+1, yy.max()+1] if len(xx) else [0]*4)
    np.testing.assert_array_equal(instances.boxes, expected_boxes)
    np.testing.assert_array_equal(segment(multi_rgb, 'blue cube'), instances.masks[instances.scores.argmax()])
    multi_depth = np.full(multi_rgb.shape[:2], .4)
    multi_depth[:, multi_rgb.shape[1]//2:] = 2.
    multi_depth[::3, ::3] = np.nan
    multi_depth[1::3, 1::3] = 10.
    filtered_instances = segment_instances(multi_rgb, 'blue cube', depth=multi_depth)
    expected_filtered = expected_masks.copy()
    for mask in expected_filtered:
        mask &= np.isfinite(multi_depth) & (multi_depth > 0)
        if mask.any():
            mask &= multi_depth <= np.median(multi_depth[mask]) + .25
    np.testing.assert_array_equal(filtered_instances.masks, expected_filtered)
    np.testing.assert_array_equal(filtered_instances.scores, expected_scores)
    hinted_instances = segment_instances(rgb, 'blue cube', box_xyxy=(.39, .41, .47, .53))
    np.testing.assert_array_equal(hinted_instances.masks, expected_hint_masks)
    np.testing.assert_array_equal(hinted_instances.scores, expected_hint_scores)
    empty = segment_instances(multi_rgb, 'blue cube', confidence_threshold=1)
    assert empty.masks.shape == (0, *multi_rgb.shape[:2]) and empty.boxes.shape == (0, 4)
    assert len(calls) == 1 and api._runtime is runtime

    evidence_dir = os.environ.get('ROBOEDEN_SEGMENTATION_EVIDENCE_DIR')
    if evidence_dir:
        destination = Path(evidence_dir)
        destination.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination / 'instances.npz', rgb=multi_rgb,
                            masks=instances.masks, scores=instances.scores, boxes=instances.boxes,
                            depth=multi_depth, filtered_masks=filtered_instances.masks,
                            filtered_boxes=filtered_instances.boxes)
