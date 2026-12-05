"""Local adapter for pinned SAM 3D Objects; upstream checkout stays unchanged."""
import os
os.environ.setdefault('LIDRA_SKIP_INIT', 'true')
os.environ.setdefault('ATTN_BACKEND', 'sdpa')
os.environ.setdefault('SPARSE_ATTN_BACKEND', 'xformers')
import gc
import torch
from sam3d_objects.pipeline.inference_pipeline_pointmap import InferencePipelinePointMap
from .config import bind_local_dinov2, local_dinov2_source


class LowMemoryPipeline(InferencePipelinePointMap):
    """Restore official Gaussian + colored mesh output, offload between stages."""
    def __init__(self, *args, dinov2_source, **kwargs):
        self.dinov2_source = local_dinov2_source(dinov2_source)
        kwargs.update(decode_formats=['gaussian', 'mesh'], compile_model=False,
                      ss_encoder_config_path=None, ss_encoder_ckpt_path=None)
        super().__init__(*args, **kwargs)
        assert self.models['slat_decoder_gs'] is not None

    def instantiate_and_load_from_pretrained(self, config, ckpt_path, **kwargs):
        config = bind_local_dinov2(config, self.dinov2_source)
        kwargs['device'] = 'cpu'
        with torch.device('cpu'):
            return super().instantiate_and_load_from_pretrained(config, ckpt_path, **kwargs)

    def _stage(self, model_names=(), condition_names=(), depth=False):
        groups = [(self.models, model_names), (self.condition_embedders, condition_names)]
        for modules, needed in groups:
            for name, module in modules.items():
                if module is not None and name not in needed:
                    module.to('cpu')
        if not depth:
            self.depth_model.model.to('cpu')
        gc.collect()
        torch.cuda.empty_cache()
        for modules, needed in groups:
            for name, module in modules.items():
                if module is not None and name in needed:
                    module.to(self.device)
        self.depth_model.device = self.device if depth else torch.device('cpu')
        self.depth_model.model.to(self.depth_model.device)
        gc.collect()
        torch.cuda.empty_cache()

    def compute_pointmap(self, *args, **kwargs):
        self._stage(depth=True)
        try:
            return super().compute_pointmap(*args, **kwargs)
        finally:
            self._stage()

    def sample_sparse_structure(self, *args, **kwargs):
        self._generation_stage = ('ss_generator', 'ss_decoder')
        self._stage(condition_names=('ss_condition_embedder',))
        try:
            return super().sample_sparse_structure(*args, **kwargs)
        finally:
            self._generation_stage = None
            self._stage()

    def sample_slat(self, *args, **kwargs):
        self._generation_stage = ('slat_generator',)
        self._stage(condition_names=('slat_condition_embedder',))
        try:
            return super().sample_slat(*args, **kwargs)
        finally:
            self._generation_stage = None
            self._stage()

    def get_condition_input(self, *args, **kwargs):
        result = super().get_condition_input(*args, **kwargs)
        # Conditioning tokens stay on GPU; DINO weights can leave before diffusion.
        torch.clear_autocast_cache()
        self._stage(model_names=self._generation_stage)
        return result

    def decode_slat(self, slat, formats=None):
        outputs = {}
        names = {'mesh': 'slat_decoder_mesh', 'gaussian': 'slat_decoder_gs',
                 'gaussian_4': 'slat_decoder_gs_4'}
        for fmt in (formats or self.decode_formats):
            self._stage((names[fmt],))
            try:
                outputs.update(super().decode_slat(slat, [fmt]))
            finally:
                self._stage()
        return outputs

    def run(self, image, mask=None, seed=42, **kwargs):
        kwargs.update(with_mesh_postprocess=False, with_texture_baking=False,
                      with_layout_postprocess=False, use_vertex_color=True,
                      decode_formats=['gaussian', 'mesh'])
        with torch.inference_mode():
            return super().run(image, mask, seed=seed, **kwargs)
