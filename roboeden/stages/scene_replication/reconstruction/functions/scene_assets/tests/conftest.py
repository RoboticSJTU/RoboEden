import uuid
import pytest
from PIL import Image
from scene_assets_mcp import sam3d,jobs

@pytest.fixture
def context(tmp_path,monkeypatch):
    monkeypatch.setenv('SCENE_ASSETS_HOME',str(tmp_path))
    run=uuid.uuid4().hex;root=tmp_path/'runs'/run/'pipeline'
    jobs.save(root/'objects/objects.json',{'objects':[{'id':'apple'}]})
    image=tmp_path/'image.png';mask=tmp_path/'mask.png'
    Image.new('RGB',(32,32),'red').save(image);Image.new('L',(32,32),255).save(mask)
    sid=uuid.uuid4().hex
    jobs.save(tmp_path/'jobs'/sid/'job.json',dict(job_id=sid,operation='object_segmentation',status='succeeded'))
    jobs.save(tmp_path/'jobs'/sid/'result.json',dict(run_id=run,object_id='apple',image=str(image),image_sha256=sam3d.digest(image),
        candidates=[dict(mask=str(mask),mask_sha256=sam3d.digest(mask))]))
    monkeypatch.setattr(sam3d,'availability',lambda:dict(paths_available={'test':True},configuration={}))
    def launch(operation,args,timeout):
        jid=uuid.uuid4().hex
        jobs.save(tmp_path/'jobs'/jid/'job.json',dict(job_id=jid,operation=operation,status='failed'))
        return dict(job_id=jid,status='queued')
    monkeypatch.setattr(jobs,'start',launch)
    return run,root,sid,image,mask
