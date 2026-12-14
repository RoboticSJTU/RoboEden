"""Public data contracts and persistent model lifecycle, without weights."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from roboeden_segmentation import SegmentationResult, initialize, segment, segment_instances
from roboeden_segmentation import api


RGB = np.zeros((6, 10, 3), dtype=np.uint8)


@pytest.fixture
def backend(monkeypatch, tmp_path):
    checkpoint = tmp_path / "sam3.pt"
    checkpoint.write_bytes(b"fixture, not real weights")
    config = tmp_path / "config.toml"
    config.write_text('schema_version=1\n[segmentation]\ncheckpoint_path="sam3.pt"\nconfidence_threshold=0.35\n')
    calls = []
    processors = []

    def build(**kwargs):
        calls.append(kwargs)
        time.sleep(.005)  # Make concurrent initialize races observable.
        return object()

    class Processor:
        def __init__(self, model, **kwargs):
            self.model = model
            self.confidence_threshold = kwargs['confidence_threshold']
            self.states = []
            self.boxes = []
            processors.append(self)

        def set_confidence_threshold(self, value):
            self.confidence_threshold = value

        def set_image(self, image):
            state = {"size": image.size}
            self.states.append(state)
            return state

        def set_text_prompt(self, *, state, prompt):
            w, h = state["size"]
            masks = torch.zeros((2, 1, h, w), dtype=torch.bool)
            masks[0, 0, 0, 0] = True
            masks[1, 0, -1, -1] = True
            state.update(scores=torch.tensor([.6, .9]), masks=masks)
            if prompt == 'missing' or self.confidence_threshold == 1:
                state.update(scores=torch.empty(0), masks=masks[:0])
            return state

        def add_geometric_prompt(self, *, box, label, state):
            self.boxes.append((box, label))
            state['scores'] = state['scores'].flip(0)
            return state

    builder = ModuleType('sam3.model_builder')
    builder.build_sam3_image_model = build
    processor_module = ModuleType('sam3.model.sam3_image_processor')
    processor_module.Sam3Processor = Processor
    monkeypatch.setitem(sys.modules, 'sam3.model_builder', builder)
    monkeypatch.setitem(sys.modules, 'sam3.model.sam3_image_processor', processor_module)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda **kw: True)
    monkeypatch.setattr(torch.cuda, 'device', lambda *a: nullcontext())
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a: None)
    monkeypatch.setattr(torch, 'autocast', lambda *a, **kw: nullcontext())
    monkeypatch.setattr(api, '_runtime', None)
    return SimpleNamespace(checkpoint=checkpoint, config=config, calls=calls, processors=processors)


def test_import_has_no_torch_or_sam3_side_effects():
    subprocess.run([sys.executable, '-B', '-c',
                    "import sys,roboeden_segmentation as s; "
                    "assert set(['initialize','segment','segment_instances','SegmentationResult']).issubset(s.__all__); "
                    "assert 'torch' not in sys.modules and 'sam3' not in sys.modules"], check=True)


@pytest.mark.parametrize('function', [segment, segment_instances])
def test_segment_requires_explicit_initialize(backend, function):
    with pytest.raises(RuntimeError, match='initialize'):
        function(RGB, 'cube')
    assert not backend.calls


def test_concurrent_initialize_loads_exactly_one_model(backend):
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(lambda _: initialize(config_path=backend.config), range(16))) == [None] * 16
    assert len(backend.calls) == len(backend.processors) == 1
    assert backend.calls[0] == dict(checkpoint_path=str(backend.checkpoint), load_from_HF=False,
                                   device='cuda', eval_mode=True, compile=False)


def test_runtime_reuse_best_mask_ownership_and_fresh_prompt_state(backend):
    initialize(config_path=backend.config)
    before = RGB.copy()
    mask = segment(RGB[:, ::-1], 'cube')
    assert mask.shape == RGB.shape[:2] and mask.dtype == np.bool_
    assert mask.flags.owndata and mask.sum() == 1 and mask[-1, -1]
    mask[:] = False
    hinted = segment(RGB, 'cube', box_xyxy=(.1, .2, .7, .8))
    assert hinted[0, 0] and hinted.sum() == 1
    repeated = segment(RGB, 'cube')
    assert repeated[-1, -1] and repeated.sum() == 1
    np.testing.assert_array_equal(RGB, before)
    assert len(backend.calls) == 1
    processor = backend.processors[0]
    np.testing.assert_allclose(processor.boxes[0][0], [.4, .5, .6, .6])
    assert processor.boxes[0][1] is True
    assert len({id(s) for s in processor.states}) == 3


def test_empty_matches_and_per_call_threshold_reset(backend):
    initialize(config_path=backend.config)
    assert not segment(RGB, 'missing').any()
    assert not segment(RGB, 'cube', confidence_threshold=1).any()
    assert segment(RGB, 'cube').any()
    assert backend.processors[0].confidence_threshold == .35
    assert len(backend.calls) == 1


def test_conflicting_initialization_does_not_replace_live_runtime(backend):
    initialize(config_path=backend.config)
    original = api._runtime
    backend.checkpoint.write_bytes(b'changed weights')
    with pytest.raises(RuntimeError, match='already initialized'):
        initialize(config_path=backend.config)
    assert api._runtime is original and len(backend.calls) == 1
    assert segment(RGB, 'cube').any()


def test_config_paths_explicit_override_and_threshold_snapshot(backend, monkeypatch):
    monkeypatch.chdir(backend.config.parent)
    initialize(checkpoint_path='sam3.pt', config_path='config.toml')
    initialize(config_path=backend.config)
    backend.config.write_text('schema_version=1\n[segmentation]\ncheckpoint_path="missing.pt"\nconfidence_threshold=0.75\n')
    assert api._runtime.threshold == .35
    initialize(checkpoint_path=backend.checkpoint, config_path=backend.config)
    assert api._runtime.threshold == .75
    assert segment(RGB, 'cube').any()
    assert len(backend.calls) == 1


@pytest.mark.parametrize('image,prompt,kwargs', [
    (RGB.astype(float), 'cube', {}), (RGB.tolist(), 'cube', {}),
    (RGB[:, :, 0], 'cube', {}), (RGB[:0], 'cube', {}), (RGB[:, :, :2], 'cube', {}),
    (RGB, '', {}), (RGB, '  ', {}), (RGB, None, {}),
    (RGB, 'cube', {'box_xyxy': [0, 0, 20, 20]}),
    (RGB, 'cube', {'box_xyxy': [.4, 0, .3, 1]}),
    (RGB, 'cube', {'box_xyxy': [0, 0, 0, 1]}),
    (RGB, 'cube', {'box_xyxy': [0, 0, np.nan, 1]}),
    (RGB, 'cube', {'box_xyxy': [[0, 0, 1, 1]]}),
    (RGB, 'cube', {'box_xyxy': ['0', '0', '1', '1']}),
    (RGB, 'cube', {'box_xyxy': [False, False, True, True]}),
    (RGB, 'cube', {'confidence_threshold': -1}),
    (RGB, 'cube', {'confidence_threshold': np.inf}),
    (RGB, 'cube', {'confidence_threshold': True}),
    (RGB, 'cube', {'confidence_threshold': '.5'}),
    (RGB, 'cube', {'depth': np.ones((6, 9), np.float32)}),
    (RGB, 'cube', {'depth': np.ones((6, 10), np.int32)}),
    (RGB, 'cube', {'depth': [[1.] * 10] * 6}),
    (RGB, 'cube', {'max_depth_deviation_m': .1}),
    (RGB, 'cube', {'depth': np.ones((6, 10)), 'max_depth_deviation_m': 0}),
    (RGB, 'cube', {'depth': np.ones((6, 10)), 'max_depth_deviation_m': np.inf}),
    (RGB, 'cube', {'depth': np.ones((6, 10)), 'max_depth_deviation_m': True}),
])
def test_invalid_requests_do_not_load_model(backend, image, prompt, kwargs):
    # Both entry points use _predict; the full validation matrix belongs here.
    with pytest.raises(ValueError):
        segment(image, prompt, **kwargs)
    assert not backend.calls


@pytest.mark.parametrize('image,kwargs', [
    (RGB.astype(float), {}),
    (RGB, {'box_xyxy': [0, 0, 20, 20]}),
    (RGB, {'depth': np.ones((6, 9), np.float32)}),
])
def test_instances_reject_invalid_requests_before_loading(backend, image, kwargs):
    with pytest.raises(ValueError):
        segment_instances(image, 'cube', **kwargs)
    assert not backend.calls


@pytest.mark.parametrize('content,error', [
    ('schema_version=2\n[segmentation]\nconfidence_threshold=0.35', ValueError),
    ('schema_version=true', ValueError),
    ('schema_version=1', ValueError),
    ('schema_version=1\n[segmentation]\nconfidence_threshold=2', ValueError),
    ('schema_version=1\n[segmentation]\nconfidence_threshold=true', ValueError),
    ('schema_version=1\n[segmentation]\nconfidence_threshold=0.35\ncheckpoint_path=""', ValueError),
    ('schema_version=1\n[segmentation]\nconfidence_threshold=0.35\ncheckpoint_path="missing.pt"', FileNotFoundError),
    ('schema_version=1\n[segmentation]\nconfidence_threshold=0.35\ncheckpoint_path="sam3.pt"\nmax_depth_deviation_m=0', ValueError),
    ('schema_version=1\n[segmentation]\nconfidence_threshold=0.35\ncheckpoint_path="sam3.pt"\nmax_depth_deviation_m=true', ValueError),
])
def test_bad_initialization_does_not_publish_runtime(backend, content, error):
    backend.config.write_text(content)
    with pytest.raises(error):
        initialize(config_path=backend.config)
    assert api._runtime is None and not backend.calls


def test_failed_cuda_initialization_can_be_retried(backend, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA'):
        initialize(config_path=backend.config)
    assert api._runtime is None
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    initialize(config_path=backend.config)
    assert len(backend.calls) == 1


def test_requires_native_bfloat16_support(backend, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda **kw: False)
    with pytest.raises(RuntimeError, match='bfloat16'):
        initialize(config_path=backend.config)
    assert api._runtime is None and not backend.calls


def test_initialization_preserves_caller_matmul_precision(backend, monkeypatch):
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    native_build = sys.modules['sam3.model_builder'].build_sam3_image_model
    def changing_builder(**kwargs):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return native_build(**kwargs)
    monkeypatch.setattr(sys.modules['sam3.model_builder'], 'build_sam3_image_model', changing_builder)
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        initialize(config_path=backend.config)
        assert not torch.backends.cuda.matmul.allow_tf32
        assert not torch.backends.cudnn.allow_tf32
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn


def test_reject_inherited_runtime_before_acquiring_lock(backend, monkeypatch):
    initialize(config_path=backend.config)
    monkeypatch.setattr(api.os, 'getpid', lambda: -1)
    with pytest.raises(RuntimeError, match='fork'):
        segment(RGB, 'cube')
    with pytest.raises(RuntimeError, match='fork'):
        initialize(config_path=backend.config)


def test_threads_serialize_inference(backend, monkeypatch):
    initialize(config_path=backend.config)
    processor = backend.processors[0]
    original = processor.set_image
    running = 0

    def checked(image):
        nonlocal running
        running += 1
        assert running == 1
        time.sleep(.005)
        result = original(image)
        running -= 1
        return result

    monkeypatch.setattr(processor, 'set_image', checked)
    with ThreadPoolExecutor(max_workers=4) as pool:
        masks = list(pool.map(lambda _: segment(RGB, 'cube'), range(8)))
    assert all(m.sum() == 1 for m in masks)
    assert len(backend.calls) == 1


def test_mask_depth_filter_removes_far_and_invalid_without_changing_inputs(backend, monkeypatch):
    initialize(config_path=backend.config)
    def predict(*, state, prompt):
        return dict(scores=torch.tensor([.9]), masks=torch.ones((1, 1, 6, 10), dtype=torch.bool))
    monkeypatch.setattr(backend.processors[0], 'set_text_prompt', predict)
    depth = np.full((6, 10), .4)
    depth.flat[:7] = 4.206
    depth.flat[7:11] = [0, np.nan, np.inf, -1]
    depth.flat[11:13] = [.65, .6501]
    before = depth.copy()
    expected = np.isfinite(depth) & (depth > 0) & (depth <= .65)
    result = segment(RGB, 'handle', depth=depth)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(depth, before)
    assert result.flags.owndata and result.dtype == np.bool_
    assert segment(RGB, 'handle').all()  # Optional filtering does not leak.
    wider = segment(RGB, 'handle', depth=depth, max_depth_deviation_m=4.)
    np.testing.assert_array_equal(wider, np.isfinite(depth) & (depth > 0))
    assert not segment(RGB, 'handle', depth=np.zeros((6, 10))).any()
    assert segment(RGB, 'handle', depth=np.full((6, 10), 4.)).all()
    assert len(backend.calls) == 1


def test_depth_reference_uses_selected_mask_only_and_no_instance_fallback(backend, monkeypatch):
    initialize(config_path=backend.config)
    depth = np.full((6, 10), 4.)
    depth[-1, -1] = .4
    # The winning instance is one pixel. Background depth cannot bias its median.
    assert segment(RGB, 'cube', depth=depth)[-1, -1]
    depth[-1, -1] = np.nan
    assert not segment(RGB, 'cube', depth=depth).any()


def test_depth_filter_configuration_snapshot_and_override(backend, monkeypatch):
    with backend.config.open('a') as stream:
        stream.write('max_depth_deviation_m=0.1\n')
    initialize(config_path=backend.config)
    def predict(*, state, prompt):
        return dict(scores=torch.tensor([.9]), masks=torch.ones((1, 1, 6, 10), dtype=torch.bool))
    monkeypatch.setattr(backend.processors[0], 'set_text_prompt', predict)
    depth = np.full((6, 10), .4)
    depth[0, 0] = .6
    assert not segment(RGB, 'cube', depth=depth)[0, 0]
    assert segment(RGB, 'cube', depth=depth, max_depth_deviation_m=.3)[0, 0]
    assert not segment(RGB, 'cube', depth=depth)[0, 0]
    backend.config.write_text(backend.config.read_text().replace('max_depth_deviation_m=0.1', 'max_depth_deviation_m=0.3'))
    initialize(config_path=backend.config)
    assert len(backend.calls) == 1
    assert segment(RGB, 'cube', depth=depth)[0, 0]


def test_all_instances_preserve_order_scores_boxes_and_owned_arrays(backend):
    initialize(config_path=backend.config)
    result = segment_instances(RGB[:, ::-1], 'cube')
    assert isinstance(result, SegmentationResult)
    assert result.masks.shape == (2, 6, 10) and result.masks.dtype == np.bool_
    assert result.scores.dtype == np.float32 and result.boxes.dtype == np.int64
    np.testing.assert_allclose(result.scores, [.6, .9])
    np.testing.assert_array_equal(result.boxes, [[0, 0, 1, 1], [9, 5, 10, 6]])
    assert all(a.flags.owndata for a in (result.masks, result.scores, result.boxes))
    state = backend.processors[0].states[-1]
    result.masks[:] = False
    result.scores[:] = -1
    result.boxes[:] = -1
    assert state['masks'].sum() == 2
    np.testing.assert_allclose(state['scores'].numpy(), [.6, .9])
    hinted = segment_instances(RGB, 'cube', box_xyxy=(.1, .2, .7, .8))
    np.testing.assert_allclose(hinted.scores, [.9, .6])
    np.testing.assert_array_equal(hinted.boxes, [[0, 0, 1, 1], [9, 5, 10, 6]])
    single = segment(RGB, 'cube', box_xyxy=(.1, .2, .7, .8))
    np.testing.assert_array_equal(single, hinted.masks[hinted.scores.argmax()])
    assert len(backend.calls) == 1  # Both entry points share one runtime.


def test_instance_empty_shapes_threshold_reset_and_depth_empties(backend):
    initialize(config_path=backend.config)
    for result in (segment_instances(RGB, 'missing'),
                   segment_instances(RGB, 'cube', confidence_threshold=1)):
        assert result.masks.shape == (0, 6, 10)
        assert result.scores.shape == (0,) and result.boxes.shape == (0, 4)
        assert result.masks.dtype == np.bool_ and result.scores.dtype == np.float32
        assert result.boxes.dtype == np.int64
    assert len(segment_instances(RGB, 'cube').scores) == 2
    filtered = segment_instances(RGB, 'cube', depth=np.zeros((6, 10)))
    assert filtered.masks.shape == (2, 6, 10) and not filtered.masks.any()
    np.testing.assert_allclose(filtered.scores, [.6, .9])
    np.testing.assert_array_equal(filtered.boxes, np.zeros((2, 4), dtype=np.int64))


def test_instances_depth_medians_are_independent_and_boxes_follow_masks(backend, monkeypatch):
    initialize(config_path=backend.config)
    native_masks = torch.zeros((3, 1, 6, 10), dtype=torch.bool)
    native_masks[0, 0, 0, :4] = True
    native_masks[1, 0, 3, 2:6] = True
    native_masks[2, 0, 5, 9] = True
    def predict(*, state, prompt):
        return dict(scores=torch.tensor([.8, .8, .9], dtype=torch.bfloat16), masks=native_masks)
    monkeypatch.setattr(backend.processors[0], 'set_text_prompt', predict)
    depth = np.full((6, 10), 10.)
    depth[0, :4] = [.4, .4, .65, 4.]
    depth[3, 2:6] = [2., 2., 2.25, 3.]
    depth[5, 9] = np.nan
    before = depth.copy()
    result = segment_instances(RGB, 'cube', depth=depth)
    expected = native_masks[:, 0].numpy().copy()
    expected[0, 0, 3] = expected[1, 3, 5] = expected[2, 5, 9] = False
    np.testing.assert_array_equal(result.masks, expected)
    np.testing.assert_array_equal(result.boxes, [[0, 0, 3, 1], [2, 3, 5, 4], [0, 0, 0, 0]])
    np.testing.assert_array_equal(depth, before)
    assert result.scores.dtype == np.float32
    assert native_masks.sum() == 9  # Filtering cannot mutate upstream state.
    assert not segment(RGB, 'cube', depth=depth).any()  # No fallback from empty winner.
    unfiltered = segment_instances(RGB, 'cube')
    np.testing.assert_array_equal(unfiltered.masks, native_masks[:, 0].numpy())
    widened = segment_instances(RGB, 'cube', depth=depth, max_depth_deviation_m=4.)
    assert widened.masks[0].sum() == 4 and widened.masks[1].sum() == 4
    assert not segment_instances(RGB, 'cube', depth=depth).masks[0, 0, 3]


def test_best_mask_ties_keep_native_first_and_empty_masks_are_not_dropped(backend, monkeypatch):
    initialize(config_path=backend.config)
    def predict(*, state, prompt):
        masks = torch.zeros((2, 1, 6, 10), dtype=torch.bool)
        masks[1, 0, 1:4, 2:8] = True
        return dict(scores=torch.tensor([.9, .9]), masks=masks)
    monkeypatch.setattr(backend.processors[0], 'set_text_prompt', predict)
    result = segment_instances(RGB, 'cube')
    assert len(result.scores) == 2
    np.testing.assert_array_equal(result.boxes, [[0, 0, 0, 0], [2, 1, 8, 4]])
    assert not segment(RGB, 'cube').any()


def test_prepared_reuses_encoding_without_prompt_state(backend):
    from roboeden_segmentation import prepare_image, segment_prepared, release_image
    initialize(config_path=backend.config)
    handle=prepare_image(RGB,max_cached_images=1)
    a=segment_prepared(handle,'cube',box_xyxy=(.1,.2,.7,.8))
    b=segment_prepared(handle,'cube')
    assert len(backend.processors[0].states)==1
    np.testing.assert_allclose(a.scores,[.9,.6]);np.testing.assert_allclose(b.scores,[.6,.9])
    newer=prepare_image(RGB,max_cached_images=1)
    with pytest.raises(ValueError,match='expired'):segment_prepared(handle,'cube')
    assert release_image(newer)
    assert not release_image(newer)


def test_geometry_configuration_rejected_before_inference(backend):
    initialize(config_path=backend.config)
    with pytest.raises(ValueError,match='calibrated K'):
        segment_instances(RGB,'absent',depth=np.ones(RGB.shape[:2],np.float32),geometry_filter={'enabled':True})
