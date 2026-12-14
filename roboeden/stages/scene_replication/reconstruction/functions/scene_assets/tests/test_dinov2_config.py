"""DINO code must come from the declared deployment, never a host Hub cache."""
from pathlib import Path
import pytest
from omegaconf import OmegaConf
from scene_assets_mcp.sam3d_backend.config import bind_local_dinov2, local_dinov2_source


def test_local_backbone_binding_preserves_checkpoint_and_options(tmp_path):
    (tmp_path/'dinov2/models').mkdir(parents=True)
    (tmp_path/'hubconf.py').touch()
    (tmp_path/'dinov2/models/vision_transformer.py').touch()
    config = OmegaConf.create({'model': [{'backbone': {
        '_target_': 'sam3d_objects.model.backbone.dit.embedder.dino.Dino',
        'dino_model': 'dinov2_vitl14_reg', 'freeze_backbone': True,
        'backbone_kwargs': {'pretrained': True, 'test_option': 7},
    }}], 'other': {'source': 'unrelated', 'count': 3}})
    original = OmegaConf.to_container(config, resolve=True)
    actual = bind_local_dinov2(config, tmp_path)
    assert OmegaConf.to_container(config, resolve=True) == original
    dino = actual.model[0].backbone
    assert dino.repo_or_dir == str(tmp_path.resolve())
    assert dino.source == 'local' and not dino.backbone_kwargs.pretrained
    assert dino.backbone_kwargs.test_option == 7
    assert dino.dino_model == 'dinov2_vitl14_reg' and dino.freeze_backbone
    assert actual.other == config.other


def test_missing_source_fails_without_cache_fallback(tmp_path):
    with pytest.raises(FileNotFoundError, match='bootstrap_sources.py --only dinov2'):
        local_dinov2_source(tmp_path)


def test_settings_and_stage_declare_dinov2(monkeypatch):
    import tomllib
    from scene_assets_mcp import sam3d
    root = Path(__file__).resolve().parents[7]
    monkeypatch.delenv('SCENE_ASSETS_DINOV2_SOURCE', raising=False)
    assert sam3d.settings()['dinov2_source'] == str(root/'runtime/third_party/dinov2')
    stage = tomllib.loads((root/'roboeden/stages/scene_replication/reconstruction/stage.toml').read_text())
    assert 'runtime/third_party/dinov2' in stage['read']
