"""Lightweight contracts and dispatch for the isolated SAM 3D backend."""
import fcntl, hashlib, json, os, re, shutil, subprocess, sys, uuid
from contextlib import contextmanager
from pathlib import Path
from . import jobs


def settings():
    project=os.environ.get('SCENE_ASSETS_PROJECT')
    if project is None:
        from roboeden_runtime.paths import repository_root
        project=repository_root()
    project=Path(project).resolve()
    return {
        'python':str(Path(os.environ.get('SCENE_ASSETS_SAM3D_PYTHON',Path(sys.prefix).parent/'roboeden-sam3d/bin/python')).expanduser().resolve()),
        'source':str(Path(os.environ.get('SCENE_ASSETS_SAM3D_SOURCE',project/'runtime/third_party/sam-3d-objects')).expanduser().resolve()),
        'dinov2_source':str(Path(os.environ.get('SCENE_ASSETS_DINOV2_SOURCE',project/'runtime/third_party/dinov2')).expanduser().resolve()),
        'checkpoint':str(Path(os.environ.get('SCENE_ASSETS_SAM3D_CHECKPOINT',project/'runtime/resources/models/sam3d/hf')).expanduser().resolve()),
        'moge_checkpoint':str(Path(os.environ.get('SCENE_ASSETS_MOGE_CHECKPOINT',project/'runtime/resources/models/moge/model.pt')).expanduser().resolve()),
        'meshoptimizer':str(Path(os.environ.get('SCENE_ASSETS_MESHOPTIMIZER_LIBRARY',project/'runtime/third_party/meshoptimizer/build/libmeshoptimizer.so')).expanduser().resolve()),
    }


def availability():
    s=settings()
    return dict(configuration=s,paths_available={'python':Path(s['python']).is_file(),
        'source':(Path(s['source'])/'sam3d_objects/pipeline/inference_pipeline_pointmap.py').is_file(),
        'dinov2_source':(Path(s['dinov2_source'])/'hubconf.py').is_file() and (Path(s['dinov2_source'])/'dinov2/models/vision_transformer.py').is_file(),
        'checkpoint':(Path(s['checkpoint'])/'pipeline.yaml').is_file(),
        'moge_checkpoint':Path(s['moge_checkpoint']).is_file(),
        'meshoptimizer':Path(s['meshoptimizer']).is_file()},
        reduction_factor=10,texture_resolution=2048,max_generation_attempts=4,max_backup_revisions=3,
        note='Path presence only; actual inference validates CUDA, weights and native dependencies.')


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def object_root(run_id,object_id):
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}',object_id):raise ValueError('Invalid object ID')
    root=jobs.folder('runs',run_id)/'pipeline'
    inventory=json.loads((root/'objects/objects.json').read_text())['objects']
    if object_id not in {o['id'] for o in inventory}:raise ValueError('Object not in prepared inventory')
    return root


@contextmanager
def ledger(run_id,object_id):
    root=object_root(run_id,object_id);p=root/'model_attempts'/object_id;p.mkdir(parents=True,exist_ok=True)
    with (p/'ledger.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        file=p/'ledger.json'
        value=json.loads(file.read_text()) if file.exists() else dict(object_id=object_id,generations=[],backup_revisions=[])
        yield value
        jobs.save(file,value)


def validate_image(path):
    from PIL import Image
    path=jobs.file(path)
    with Image.open(path) as im:
        if im.width<16 or im.height<16:raise ValueError('Image must be at least 16x16 pixels')
        im.verify()
    return path


def start_segmentation(run_id,object_id,image_path,prompt,source_frame,timeout_seconds):
    object_root(run_id,object_id)
    if not prompt.strip() or not source_frame.strip():raise ValueError('Need SAM3 prompt and source frame provenance')
    image=validate_image(image_path)
    return jobs.start('object_segmentation',dict(run_id=run_id,object_id=object_id,image=image,
        image_sha256=digest(image),prompt=prompt,source_frame=source_frame),timeout_seconds)


def start_generation(run_id,object_id,segmentation_job_id,mask_index,selection_reason,feedback,seed,timeout_seconds):
    object_root(run_id,object_id)
    if not selection_reason.strip():raise ValueError('Need visual selection reason')
    if not 0<=seed<2**32:raise ValueError('Seed must be an unsigned 32-bit integer')
    state=jobs.get(segmentation_job_id)
    if state['status']!='succeeded' or state['operation']!='object_segmentation':raise ValueError('Need a succeeded object segmentation job')
    seg=state['result']
    if (seg['run_id'],seg['object_id'])!=(run_id,object_id):raise ValueError('Segmentation belongs to another object/run')
    if not 0<=mask_index<len(seg['candidates']):raise ValueError('Invalid mask candidate index')
    image=seg['image'];mask=seg['candidates'][mask_index]['mask']
    if digest(image)!=seg['image_sha256'] or digest(mask)!=seg['candidates'][mask_index]['mask_sha256']:
        raise ValueError('Reviewed segmentation files changed')
    backend=availability()
    if not all(backend['paths_available'].values()):raise RuntimeError('SAM 3D deployment paths unavailable; inspect capabilities')
    with ledger(run_id,object_id) as value:
        from .rgbd_runs import limits
        maximum=limits(run_id)['sam3d_generation_attempts']
        if len(value['generations'])>=maximum:raise ValueError(f'SAM 3D generation budget exhausted: maximum {maximum} per run/object')
        if value['generations'] and not feedback.strip():raise ValueError('Retry requires main-agent feedback describing the failure/recovery or a revised view selection reason')
        if any(jobs.get(x['job_id'])['status'] in ('queued','running') for x in value['generations']):
            raise ValueError('Previous generation is still active; poll or cancel it before retrying')
        attempt=len(value['generations'])+1
        args=dict(run_id=run_id,object_id=object_id,attempt=attempt,image=image,mask=mask,
            image_sha256=digest(image),mask_sha256=digest(mask),segmentation_job_id=segmentation_job_id,
            mask_index=mask_index,selection_reason=selection_reason,feedback=feedback,seed=seed,backend=backend['configuration'])
        job=jobs.start('sam3d_generation',args,timeout_seconds)
        value['generations'].append(dict(job_id=job['job_id'],attempt=attempt,selection_reason=selection_reason,
            feedback=feedback,image_sha256=args['image_sha256'],mask_sha256=args['mask_sha256']))
    return {**job,'attempt':attempt,'remaining_attempts':maximum-attempt}


def attempts(run_id,object_id):
    root=object_root(run_id,object_id);path=root/'model_attempts'/object_id/'ledger.json'
    result=json.loads(path.read_text()) if path.exists() else dict(object_id=object_id,generations=[],backup_revisions=[])
    for entry in result['generations']:entry['status']=jobs.get(entry['job_id'])['status']
    return result


def reserve_backup_revision(run_id,object_id,baseline_mesh,feedback):
    baseline_mesh=jobs.file(baseline_mesh)
    if Path(baseline_mesh).suffix.lower()!='.glb':raise ValueError('Backup baseline must be a GLB')
    from .mesh import load
    load(baseline_mesh)
    if not feedback.strip():raise ValueError('Feedback must describe the requested modification')
    with ledger(run_id,object_id) as value:
        count=len(value['backup_revisions'])
        from .rgbd_runs import limits
        maximum=limits(run_id)['backup_revision_attempts']
        if count>=maximum:raise ValueError(f'Backup modification budget exhausted: maximum {maximum} revisions')
        entry=dict(run_id=run_id,object_id=object_id,feedback_revision_count=count+1,baseline_mesh=baseline_mesh,baseline_sha256=digest(baseline_mesh),feedback=feedback)
        value['backup_revisions'].append(entry)
    return entry


def segment(args,output):
    import numpy as np
    from PIL import Image
    from roboeden_segmentation import initialize,segment_instances
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    if digest(args['image'])!=args['image_sha256']:raise ValueError('Input RGB changed while queued')
    rgb=np.asarray(Image.open(args['image']).convert('RGB'));Image.fromarray(rgb).save(output/'image.png')
    initialize();prediction=segment_instances(rgb,args['prompt'],confidence_threshold=.2)
    candidates=[]
    for i,(mask,score,box) in enumerate(zip(prediction.masks,prediction.scores,prediction.boxes)):
        if not mask.any():continue
        path=output/f'mask_{i}.png';Image.fromarray(mask.astype(np.uint8)*255).save(path)
        overlay=rgb.copy();overlay[mask]=(.65*rgb[mask]+.35*np.array([25,235,95])).astype(np.uint8)
        preview=output/f'mask_{i}_overlay.jpg';Image.fromarray(overlay).save(preview)
        candidates.append(dict(mask=str(path),mask_sha256=digest(path),overlay=str(preview),
            score=float(score),box_xyxy=box.tolist(),pixels=int(mask.sum()),sam_index=i))
    if not candidates:raise RuntimeError('SAM3 returned no nonempty instances; revise prompt or view')
    result=dict(run_id=args['run_id'],object_id=args['object_id'],model='SAM3',image=str(output/'image.png'),
        image_sha256=digest(output/'image.png'),source_frame=args['source_frame'],prompt=args['prompt'],
        candidates=candidates,quality_accepted=False,next='Visually select a candidate mask; scores are advisory.')
    jobs.save(output/'segmentation.json',result);return result


def generate(args,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    for field in ['image','mask']:
        if digest(args[field])!=args[field+'_sha256']:raise ValueError('Input changed while queued: '+field)
        shutil.copy2(args[field],output/(field+'.png'))
    request={**args,'image':str(output/'image.png'),'mask':str(output/'mask.png')}
    jobs.save(output/'request.json',request)
    env=dict(os.environ);env.pop('PYTHONPATH',None);env.pop('PYTHONHOME',None)
    subprocess.run([args['backend']['python'],'-I','-m','scene_assets_mcp.sam3d_backend.worker',str(output/'request.json')],env=env,check=True)
    return json.loads((output/'asset.json').read_text())


def select_model(run_id,object_id,glb_path,review_json):
    """Select a reviewed raw model into a new immutable generation snapshot."""
    root=object_root(run_id,object_id);glb=Path(jobs.file(glb_path));review=Path(jobs.file(review_json))
    data=json.loads(review.read_text());sha=digest(glb)
    if (data.get('object_id')!=object_id or data.get('mesh_sha256')!=sha or data.get('reviewed') is not True
        or type(data.get('quality_accepted')) is not bool or not str(data.get('reason','')).strip()):
        raise ValueError('Review must bind object_id/mesh_sha256, reviewed=true, quality_accepted bool and reason')
    if not data['quality_accepted'] and not data.get('selected_for_delivery'):
        raise ValueError('Failed candidate needs explicit selected_for_delivery=true for degraded delivery')
    evidence_hashes={}
    for key in ['reference_images','render_images']:
        if not isinstance(data.get(key),list) or not data[key]:raise ValueError('Review requires '+key)
        for p in data[key]:
            file=validate_image(p);evidence_hashes[file]=digest(file)
    from .mesh import load
    load(str(glb))
    with (root/'selection.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        pointer=root/'model_selection.json';previous=json.loads(pointer.read_text()) if pointer.exists() else {'objects':{}}
        snapshot=root/'selected_models'/uuid.uuid4().hex;snapshot.mkdir(parents=True)
        entries=previous['objects'].copy()
        for oid,old in entries.items():
            if oid!=object_id:shutil.copytree(Path(previous['generated_directory'])/oid,snapshot/oid)
        dest=snapshot/object_id;dest.mkdir();shutil.copy2(glb,dest/'model.glb');shutil.copy2(review,dest/'review.json')
        entries[object_id]=dict(mesh_sha256=sha,review_sha256=digest(review),evidence_sha256=evidence_hashes,quality_accepted=data['quality_accepted'],reason=data['reason'],source=data.get('source','agent-selected generated model'))
        jobs.save(dest/'asset.json',entries[object_id])
        result=dict(generated_directory=str(snapshot),selection_id=snapshot.name,objects=entries)
        jobs.save(pointer,result)
    return {**result,'next':'Register the selected snapshot; keep quality failure flags when delivery is degraded.'}


def selected_models(root):
    root=Path(root);data=json.loads((root/'model_selection.json').read_text())
    ids={o['id'] for o in json.loads((root/'objects/objects.json').read_text())['objects']}
    if not data['objects'] or not set(data['objects']) <= ids:
        raise ValueError('Expected reviewed selections for known inventory objects')
    for oid,entry in data['objects'].items():
        p=Path(data['generated_directory'])/oid
        if json.loads((p/'asset.json').read_text())!=entry:raise ValueError('Selected provenance changed')
        if not entry.get('evidence_sha256'):raise ValueError('Selection lacks reference/render evidence hashes; review and select again')
        for path,sha in entry['evidence_sha256'].items():
            if digest(path)!=sha:raise ValueError('Selected review evidence changed')
        if digest(p/'model.glb')!=entry['mesh_sha256'] or digest(p/'review.json')!=entry['review_sha256']:
            raise ValueError('Selected mesh or review bytes changed; select and review a new snapshot')
    return data
