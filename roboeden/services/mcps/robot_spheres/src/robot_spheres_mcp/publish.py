"""Final artifacts live beside the original URDF; intermediate jobs remain separate."""
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from .config import PROJECT,VAMP
from .model import Model,save,digest
from .pipeline import load_bundle
from .paths import local_record, local_path
from .containment import require_accepted_bundle
from .self_filter import model_reserve,with_reserve
from .python_bindings import prepare as prepare_python_bindings



def snapshot_paths(value, job_dir, final_dir):
    """Make published build records independent of disposable job directories."""
    if isinstance(value, dict):
        return {key: snapshot_paths(item, job_dir, final_dir) for key, item in value.items()}
    if isinstance(value, list):
        return [snapshot_paths(item, job_dir, final_dir) for item in value]
    if isinstance(value, str) and value.startswith(str(job_dir) + '/'):
        relative = Path(value).relative_to(job_dir)
        if relative == Path('robot_spheres.urdf'):
            relative = Path('model/robot_spheres.urdf')
        return str(Path(final_dir) / relative)
    return value


def persist_build_records(directory, job_dir, final_dir):
    for name in ('build_report.json', 'compile_command.json', 'cricket.json'):
        path = Path(directory) / name
        save(path, snapshot_paths(json.loads(path.read_text()), job_dir, final_dir))


def robot_directory(model):
    dest=model.path.parent
    if not dest.is_relative_to((PROJECT/'runtime/resources/robots').resolve()):
        raise ValueError('Final artifacts must live beside a source URDF under this project robot_configs; import/copy the source model there first')
    return dest


def stem_check(stem):
    if not re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,63}',stem):raise ValueError('output_stem must be a simple identifier')


def extract(model_dir,root_link,output_stem):
    model,records,_=load_bundle(model_dir);stem_check(output_stem);dest=robot_directory(model)
    if root_link not in model.links:raise ValueError('Unknown subtree root link')
    keep={root_link};joints=[]
    for j in model.ordered:
        if j['parent'] in keep:keep.add(j['child']);joints.append(j['name'])
    if len(keep)==1:raise ValueError('Selected root has no descendant links')
    root=ET.Element('robot',name=model.xml.get('name','robot')+'_'+output_stem)
    for e in model.xml:
        if e.tag=='material' or (e.tag=='link' and e.get('name') in keep) or (e.tag=='joint' and e.get('name') in joints):root.append(copy.deepcopy(e))
    for e in root.findall('joint'):
        mimic=e.find('mimic')
        if mimic is not None and mimic.get('joint') not in joints:raise ValueError('Mimic dependency escapes subtree')
    for mesh in root.findall('.//mesh'):mesh.set('filename',str(model.resolve(mesh.get('filename'))))
    source=dest/(output_stem+'_source.urdf');seed=dest/(output_stem+'_seed_spheres.json');attachment=dest/(output_stem+'_attachment.json')
    for p in (source,seed,attachment):
        if p.exists():raise ValueError(f'No clobber: {p} exists; choose another stem')
    tree=ET.ElementTree(root);ET.indent(tree)
    with source.open('xb') as f:tree.write(f,encoding='utf-8',xml_declaration=True)
    seed.write_text(json.dumps([r for r in records if r['link'] in keep],indent=2))
    incoming=next((j for j in model.joints if j['child']==root_link),None)
    note=dict(full_robot_urdf=str(model.path),root_link=root_link,root_pose='Identity in standalone model. For world queries use T_world_gripper_root from full-robot FK/base pose; no arm or mount is included.',incoming_joint={k:v for k,v in incoming.items() if k not in ('transform','axis')} if incoming else None,T_parent_root_at_joint_zero=incoming['transform'].tolist() if incoming else None,retained_joints=joints,scope='Kinematic subtree, inertial/visual/collision/materials preserved; simulator extensions/transmissions are not copied.')
    save(attachment,note)
    return dict(urdf=str(source),initial_spheres_json=str(seed),attachment=str(attachment),root_link=root_link,links=sorted(keep),next='start_spherization(urdf, initial_spheres_json), then start_vamp_build and publish_robot with matching gripper output_stem')


def publish(model_dir,build_dir,stem,sync,replace_existing=False,binding_optimization='1'):
    # Serialize robot/gripper publications: both update one profile and binding.
    bundle=json.loads((Path(model_dir)/'manifest.json').read_text())
    source_dir=local_path(bundle['source_urdf'],model_dir).resolve().parent
    locks=PROJECT/'runs/support/robot_spheres/publication_locks';locks.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(str(source_dir).encode()).hexdigest()
    with (locks/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _publish(model_dir,build_dir,stem,sync,replace_existing,binding_optimization)


def _publish(model_dir,build_dir,stem,sync,replace_existing=False,binding_optimization='1'):
    model,records,manifest=load_bundle(model_dir);stem_check(stem);dest=robot_directory(model);build_dir=Path(build_dir)
    require_accepted_bundle(model,records,manifest,model_dir)
    report=json.loads((build_dir/'build_report.json').read_text());request=json.loads((build_dir/'request.json').read_text())['arguments']
    if (report.get('source_urdf_sha256')!=manifest['source']['urdf_sha256'] or report.get('source_assets')!=manifest['source']['assets'] or report['source_spheres_sha256']!=manifest['spheres_sha256'] or digest(build_dir/'robot.hh')!=report['header_sha256']):
        raise ValueError('Build does not match selected model/header hash')
    module=report['module_name']
    reserve=model_reserve(model_dir,manifest['spheres_sha256'])
    profile_path=dest/'robot_config.json'
    profile=json.loads(profile_path.read_text()) if profile_path.exists() else None
    if profile is None:raise ValueError('Create robot_config.json before publication so native Python bindings can be compiled')
    if stem not in profile.get('models',{}):raise ValueError('Register output_stem in robot_config.json.models before publication')
    paths={'urdf':dest/(stem+'_spheres.urdf'),'spheres':dest/(stem+'_spheres.json'),'header':dest/(stem+'_vamp.hh'),'manifest':dest/(stem+'_vamp.json'),'build_dir':dest/(stem+'_vamp_build'),'rebuild':dest/(stem+'_rebuild.sh')}
    vamp_header=VAMP/'src/impl/vamp/robots'/f'{module}.hh'
    if replace_existing:
        previous=local_record(json.loads(paths['manifest'].read_text()),dest)
        if previous.get('vamp_header'):
            previous['vamp_header']=str(VAMP/Path(previous['vamp_header']).relative_to(previous['vamp_source']))
        if previous['source_urdf']!=str(model.path) or previous['vamp_module']!=module or previous['class_name']!=report['class_name']:
            raise ValueError('Replacement must preserve source, module and class identity')
        if sync and previous.get('vamp_header')!=str(vamp_header):
            raise ValueError('Replacement cannot overwrite an unrelated synchronized header')
    else:
        for p in list(paths.values())+([vamp_header] if sync else []):
            if p.exists():raise ValueError(f'No clobber: {p} already exists; use a new output_stem (or explicit replacement)')
    stage=Path(tempfile.mkdtemp(prefix='.spheres-publish-',dir=dest));installed=[];backups=[]
    try:
        for key in ('urdf','spheres','header'):
            src={'urdf':Path(model_dir)/'robot_spheres.urdf','spheres':Path(model_dir)/'spheres.json','header':build_dir/'robot.hh'}[key];shutil.copy2(src,stage/paths[key].name)
        target=stage/paths['build_dir'].name;target.mkdir();snapshot=target/'model';snapshot.mkdir()
        for name in ('manifest.json','spheres.json','robot_spheres.urdf','certificate.json','quality.json'):
            shutil.copy2(Path(model_dir)/name,snapshot/name)
        for name in ('robot.hh','robot.srdf','cricket.json','collision_check.cpp','collision_check','build_report.json','joint_order.json','compile_command.json'):
            shutil.copy2(build_dir/name,target/name)
        persist_build_records(target, build_dir, paths['build_dir'])
        report=snapshot_paths(report, build_dir, paths['build_dir'])
        req=dict(request);req['model_dir']=str(paths['build_dir']/'model');req['srdf']=str(paths['build_dir']/'robot.srdf');req['exclusion_policy']='rigid_only'
        result=dict(schema_version=1,source_urdf=str(model.path),sphere_urdf=str(paths['urdf']),spheres_json=str(paths['spheres']),header=str(paths['header']),build_dir=str(paths['build_dir']),vamp_source=str(VAMP),vamp_header=str(vamp_header) if sync else None,vamp_module=module,class_name=report['class_name'],joint_order=report['joint_order'],spheres_sha256=manifest['spheres_sha256'],header_sha256=report['header_sha256'],sphere_urdf_sha256=digest(stage/paths['urdf'].name),build_arguments=req,validation=report,rebuild_command=f'python -m robot_spheres_mcp.rebuild {paths["manifest"]}')
        save(stage/paths['manifest'].name,result)
        if profile is not None:
            updated_profile=with_reserve(profile,stem,reserve)
            updated_profile['python_bindings']=prepare_python_bindings(dest,stage,updated_profile,optimization=binding_optimization)
            save(stage/'robot_config.json',updated_profile)
        script='#!/usr/bin/env bash\nset -euo pipefail\nROBOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\nPROJECT_DIR="$ROBOT_DIR"\nwhile [[ ! -f "$PROJECT_DIR/AGENTS.md" ]]; do\n  [[ "$PROJECT_DIR" != / ]] || exit 1\n  PROJECT_DIR="$(dirname "$PROJECT_DIR")"\ndone\nsource "$PROJECT_DIR/roboeden/tools/installation/activate.sh"\nenv -u LD_LIBRARY_PATH ROBOT_SPHERES_PROJECT="$PROJECT_DIR" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m robot_spheres_mcp.rebuild "$ROBOT_DIR/'+paths['manifest'].name+'"\n'
        (stage/paths['rebuild'].name).write_text(script);(stage/paths['rebuild'].name).chmod(0o755)
        if replace_existing:
            backup=stage/'previous';backup.mkdir()
            for index,path in enumerate(list(paths.values())+([vamp_header] if sync else [])):
                if path.exists():
                    saved=backup/str(index);path.rename(saved);backups.append((path,saved))
        target.rename(paths['build_dir']);installed.append(paths['build_dir'])
        for key in ('urdf','spheres','header','rebuild','manifest'):
            os.link(stage/paths[key].name,paths[key]);installed.append(paths[key])
        if sync:os.link(stage/paths['header'].name,vamp_header);installed.append(vamp_header)
        if profile is not None:
            saved=stage/'previous_robot_config.json'
            profile_path.rename(saved);backups.append((profile_path,saved))
            os.link(stage/'robot_config.json',profile_path);installed.append(profile_path)
        return {**result,'python_bindings':updated_profile['python_bindings']}
    except BaseException:
        for p in reversed(installed):
            if p.is_dir():shutil.rmtree(p)
            else:p.unlink()
        for path,saved in reversed(backups):saved.rename(path)
        raise
    finally:shutil.rmtree(stage)
