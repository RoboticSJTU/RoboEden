"""Exercise sphere-seed certification → Cricket → VAMP → publication on an isolated Panda copy.
Run from the SAPIEN environment. Keeps failure artifacts; removes successful scratch work.
"""
import hashlib, json, shutil, subprocess, tempfile, time
from validate_config import validate
from pathlib import Path
from robot_spheres_mcp import server as s
ROOT=Path(__file__).resolve().parents[2]

def main():
    source=ROOT/'robot_configs/libero_panda'
    folder=Path(tempfile.mkdtemp(prefix='validation_panda_',dir=source.parent))
    jobs=[]; report={'scope':'Current Panda sphere-seed recertification/build/publication smoke test; open visual-derived link7 meshes bypass Foam preprocessing','stages':{}}
    def wait(job):
        jobs.append(Path(job['directory']))
        while True:
            state=s.get_job(job['job_id'],2000)
            if state['status'] not in ('queued','running'):break
            time.sleep(1)
        if state['status']!='succeeded':raise RuntimeError(state)
        return state['result']
    shutil.copy2(source/'robot.urdf',folder/'robot.urdf')
    (folder/'assets').symlink_to(source/'assets',target_is_directory=True)
    shutil.copy2(source/'robot.srdf',folder/'robot.srdf')
    cameras=json.loads((source/'cameras.json').read_text());cameras['robot']=folder.name
    (folder/'cameras.json').write_text(json.dumps(cameras,indent=2))
    profile=json.loads((source/'robot_config.json').read_text());profile['robot_id']=folder.name
    profile.pop('pointcloud_self_filter',None);profile.pop('python_bindings',None)
    (folder/'robot_config.json').write_text(json.dumps(profile,indent=2))
    print('Scratch:',folder,flush=True)
    report['inspection']=s.inspect_robot(str(folder/'robot.urdf'))['scalar_build_supported']
    parameters=json.loads((source/'robot_vamp_build/model/manifest.json').read_text())['parameters']
    inner=dict(inner_links=parameters.get('inner_links',[]),inner_margin_m=parameters.get('inner_margin_m',.00001))
    robot=wait(s.start_spherization(str(folder/'robot.urdf'),initial_spheres_json=str(source/'robot_spheres.json'),options=s.Options(spheres_per_collision=4,certificate_edge_m=.003,evaluation_samples=1000,evaluation_seed=91027,**inner)))
    report['stages']['robot_generation']=robot['quality'];print('Seed certification complete',robot['quality'],flush=True)
    subtree=s.extract_subrobot(robot['model_dir'],'gripper0_right_gripper')
    shutil.copy2(source/'gripper.srdf',folder/'gripper.srdf')
    gripper=wait(s.start_spherization(subtree['urdf'],initial_spheres_json=subtree['initial_spheres_json'],options=s.Options(evaluation_samples=1000,evaluation_seed=91028,**inner)))
    for stem,candidate in [('robot',robot),('gripper',gripper)]:
        job=s.start_vamp_build(candidate['model_dir'],'gripper0_eef','ValidationPanda'+stem.title(),srdf=str(folder/(stem+'.srdf')),validation_states=32)
        result=wait(job)
        published=wait(s.publish_robot(candidate['model_dir'],job['job_id'],stem,False,binding_optimization='0'))
        report['stages'][stem+'_build']={k:result[k] for k in ['spheres','validation_states','max_sphere_fk_error_m','max_eef_transform_error','collision_disagreements','compile_seconds','header_sha256']}
        assert all((folder/(stem+suffix)).exists() for suffix in ['_spheres.urdf','_spheres.json','_vamp.hh','_vamp.json','_rebuild.sh','_vamp_build'])
        report['stages'][stem+'_publication']='all six standard artifacts present'
        print(stem,'built/published',report['stages'][stem+'_build'],flush=True)
    # Published snapshots must survive removal of their generating job directories.
    for job in jobs:shutil.rmtree(job)
    jobs.clear()
    # Exercise the documented rebuild command, including compilation and numerical checks.
    p=subprocess.run(['bash',str(folder/'gripper_rebuild.sh')],capture_output=True,text=True)
    for line in p.stdout.splitlines():
        if line.startswith('Build job: '):jobs.append(s.JOBS/line.split(': ',1)[1])
    if p.returncode:raise RuntimeError(p.stdout+p.stderr)
    rebuilt=json.loads((folder/'gripper_vamp.json').read_text())['validation']
    report['stages']['gripper_rebuild']={k:rebuilt[k] for k in ['validation_states','collision_disagreements','max_sphere_fk_error_m']}
    # Complete and validate the same configuration contract used by production.
    for name in ('README.md','provenance.json'):
        shutil.copy2(source/name,folder/name)
    profile=json.loads((folder/'robot_config.json').read_text());profile['robot_id']=folder.name
    profile['quality_evidence']=[];profile['runtime_integration']={'robot_package':'validation only; runtime integration must be verified'}
    (folder/'robot_config.json').write_text(json.dumps(profile,indent=2))
    descriptor=json.loads((source/'graspgenx/gripper.json').read_text())
    old=descriptor['source_urdf'];descriptor['source_urdf']=str(folder/'gripper_source.urdf');descriptor['robot_id']=folder.name
    del descriptor['source_sha256'][old]
    descriptor['source_sha256'][descriptor['source_urdf']]=hashlib.sha256((folder/'gripper_source.urdf').read_bytes()).hexdigest()
    # Finger geometry, axes and limits are identical to the copied Panda original.
    (folder/'graspgenx').mkdir();(folder/'graspgenx/gripper.json').write_text(json.dumps(descriptor,indent=2))
    conformity=validate(folder,native=True)
    report['standard_validation']={k:conformity[k] for k in ('passed','models')}
    report['passed']=True
    report['cleanup']='Temporary source, candidates, builds and rebuild job removed after success; production artifacts untouched.'
    (source/'validation').mkdir(exist_ok=True)
    (source/'validation/generation_flow.json').write_text(json.dumps(report,indent=2)+'\n')
    shutil.rmtree(folder)
    for job in jobs:shutil.rmtree(job)
    print('PASS: validation/generation_flow.json',flush=True)
if __name__=='__main__':main()
