"""Explicitly regenerate and validate a published header in a bounded MCP worker."""
import json
import sys
import time
from pathlib import Path
from .model import digest
from .paths import read_publication
from .server import start,get_job,cancel_job
from .publish import publish


def main():
    path=Path(sys.argv[1]).resolve();metadata=read_publication(path)
    for key,hashkey in [('spheres_json','spheres_sha256'),('sphere_urdf','sphere_urdf_sha256')]:
        if digest(metadata[key])!=metadata[hashkey]:raise ValueError('Published model changed; refine and publish a new candidate instead of using stale validation')
    job=start('build',metadata['build_arguments'],3600);print('Build job:',job['job_id'],flush=True)
    try:
        while True:
            state=get_job(job['job_id'],1000)
            if state['status'] not in ('queued','running'):break
            time.sleep(1)
    except KeyboardInterrupt:
        cancel_job(job['job_id']);raise
    if state['status']!='succeeded':raise RuntimeError(state)
    profile=json.loads((path.parent/'robot_config.json').read_text())
    # Reuse the publication transaction: native Python compilation must succeed
    # before the previous header, snapshot or profile is replaced.
    result=publish(metadata['build_arguments']['model_dir'],job['directory'],
                   path.name.removesuffix('_vamp.json'),bool(metadata.get('vamp_header')),
                   replace_existing=True,
                   binding_optimization=profile.get('python_bindings',{}).get('optimization','1'))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
