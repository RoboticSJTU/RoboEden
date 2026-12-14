"""Bind checkpoint DINO definitions to the explicitly deployed local source."""
from pathlib import Path


def local_dinov2_source(directory):
    source = Path(directory).expanduser().resolve()
    for relative in ('hubconf.py', 'dinov2/models/vision_transformer.py'):
        if not (source / relative).is_file():
            raise FileNotFoundError(
                f'Missing local DINOv2 source: {source / relative}; '
                'run roboeden/tools/installation/bootstrap_sources.py --only dinov2'
            )
    return source


def bind_local_dinov2(config, directory):
    """Copy configuration without modifying checkpoint files or model weights."""
    from omegaconf import OmegaConf
    source = local_dinov2_source(directory)
    copied = OmegaConf.create(OmegaConf.to_container(config, resolve=True))

    def visit(value):
        if OmegaConf.is_dict(value):
            if value.get('_target_', '').endswith('.dino.Dino'):
                value.repo_or_dir = str(source)
                value.source = 'local'
                # The SAM3D checkpoint supplies these parameters. Loading any
                # separate pretrained backbone would add an undeclared download.
                backbone = dict(value.get('backbone_kwargs') or {})
                backbone['pretrained'] = False
                value.backbone_kwargs = backbone
            for item in value.values():
                visit(item)
        elif OmegaConf.is_list(value):
            for item in value:
                visit(item)

    visit(copied)
    return copied
