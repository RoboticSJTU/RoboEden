"""One isolated SAM 3D + fixed 10x reduction + UV export job (module CLI)."""
from pathlib import Path
import gc,json,os,sys,time

def main(request_path):
    request_path=Path(request_path).resolve();args=json.loads(request_path.read_text());out=request_path.parent
    os.environ.setdefault('LIDRA_SKIP_INIT','true')
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
    sys.path.insert(0,args['backend']['source'])
    import numpy as np
    from PIL import Image
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from huggingface_hub import hf_hub_download
    from .pipeline import LowMemoryPipeline
    from .postprocess import export_textured
    from ..jobs import save
    if not torch.cuda.is_available():raise RuntimeError('SAM 3D requires CUDA')
    torch.set_num_threads(4)
    checkpoint=Path(args['backend']['checkpoint'])
    config=OmegaConf.load(checkpoint/'pipeline.yaml')
    config.workspace_dir=str(checkpoint);config.compile_model=False;config.decode_formats=['gaussian','mesh']
    config.rendering_engine='pytorch3d';config.depth_model.device='cpu'
    config.depth_model.model.pretrained_model_name_or_path=args['backend']['moge_checkpoint']
    if not Path(args['backend']['moge_checkpoint']).is_file():raise FileNotFoundError('Prepare the pinned MoGe checkpoint before running')
    config.ss_encoder_config_path=None;config.ss_encoder_ckpt_path=None
    def validate(value):
        if OmegaConf.is_dict(value):
            target=value.get('_target_')
            if target and not target.startswith(('sam3d_objects.','moge.','torch.','torchvision.')):
                raise ValueError('Unexpected checkpoint configuration target')
            for v in value.values():validate(v)
        elif OmegaConf.is_list(value):
            for v in value:validate(v)
    validate(config)
    for key,value in config.items():
        if key.endswith(('_config_path','_ckpt_path')) and value:
            p=checkpoint/value
            if not p.is_file() or not p.stat().st_size:raise FileNotFoundError(p)
    image=np.asarray(Image.open(args['image']).convert('RGB'))
    mask=np.asarray(Image.open(args['mask']).convert('L'))
    if mask.shape!=image.shape[:2] or not mask.any():raise ValueError('Nonempty mask must match RGB dimensions')
    init=time.perf_counter()
    kwargs={k:instantiate(v) if OmegaConf.is_config(v) else v for k,v in config.items() if k!='_target_'}
    pipeline=LowMemoryPipeline(dinov2_source=args['backend']['dinov2_source'],**kwargs);init_seconds=time.perf_counter()-init
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    result=pipeline.run(image,mask,seed=args['seed']);raw=result['glb']
    raw.export(out/'native_vertex_color.glb');result['gs'].save_ply(str(out/'gaussian.ply'))
    pose={k:v.detach().cpu().tolist() for k,v in result.items() if k in ('rotation','translation','scale') and isinstance(v,torch.Tensor)}
    save(out/'inferred_pose.json',pose)
    inference_seconds=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated()/2**20
    del pipeline,result;gc.collect();torch.cuda.empty_cache()
    metrics=export_textured(raw,out/'textured',args['backend']['meshoptimizer'])
    asset=dict(run_id=args['run_id'],object_id=args['object_id'],attempt=args['attempt'],
        model='SAM 3D Objects',source='sam3d',mesh=str(out/'textured/model.glb'),
        native_mesh=str(out/'native_vertex_color.glb'),gaussian=str(out/'gaussian.ply'),
        texture=str(out/'textured/base_color.png'),sha256=metrics['sha256'],units='native unregistered',
        coordinates='GLB y-up; metric scale and world pose must be registered from observed object points',
        quality_accepted=False,selection_reason=args['selection_reason'],feedback=args['feedback'],
        segmentation_job_id=args['segmentation_job_id'],image_sha256=args['image_sha256'],mask_sha256=args['mask_sha256'],
        seed=args['seed'],init_seconds=init_seconds,inference_export_seconds=inference_seconds,
        inference_peak_allocated_mib=peak,postprocess=metrics,asset_path=str(out/'asset.json'))
    save(out/'asset.json',asset)
    print(json.dumps(asset),flush=True)

if __name__=='__main__':main(sys.argv[1])
