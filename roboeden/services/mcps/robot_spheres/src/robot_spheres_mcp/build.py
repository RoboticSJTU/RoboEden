"""Generate into a job directory; compile a collision-only executable, never alter installed VAMP."""
import itertools
import json
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from .model import save,digest
from .config import VAMP
from .pipeline import load_bundle
from .containment import require_accepted_bundle


def exclusion_pairs(model,srdf=None,policy='rigid_only'):
    frames=model.rigid_frames();pairs={frozenset((a,b)) for a,b in itertools.combinations(model.links,2) if frames[a][0]==frames[b][0]}
    if policy=='adjacent':pairs.update(frozenset((j['parent'],j['child'])) for j in model.joints)
    elif policy!='rigid_only':raise ValueError('policy must be rigid_only or adjacent')
    if srdf:
        for e in ET.parse(srdf).getroot().findall('disable_collisions'):
            a,b=e.get('link1'),e.get('link2')
            if a not in model.links or b not in model.links or a==b:raise ValueError('SRDF references invalid links')
            pairs.add(frozenset((a,b)))
    return pairs


def write_srdf(model,pairs,path):
    root=ET.Element('robot',name=model.xml.get('name','robot'))
    for a,b in sorted(sorted(p) for p in pairs):ET.SubElement(root,'disable_collisions',link1=a,link2=b,reason='Explicit policy or input SRDF')
    tree=ET.ElementTree(root);ET.indent(tree);tree.write(path,encoding='utf-8',xml_declaration=True)


def execute(command,cwd):
    print('EXEC',json.dumps(list(map(str,command))),flush=True)
    subprocess.run(list(map(str,command)),cwd=cwd,check=True)


HARNESS=r'''
#include <array>
#include <iomanip>
#include <iostream>
#include "robot.hh"
using Robot = vamp::robots::CLASS_NAME;
int main() {
  std::cout << std::setprecision(9);
  unsigned count; if (!(std::cin >> count)) return 2;
  for (unsigned n=0;n<count;++n) {
    std::array<float,Robot::dimension> q;
    for (auto &v:q) if (!(std::cin>>v)) return 3;
    constexpr auto width=vamp::FloatVectorWidth;
    Robot::ConfigurationBlock<width> block;
    for (unsigned j=0;j<q.size();++j) block[j]=vamp::FloatVector<width>(q[j]);
    Robot::Spheres<width> spheres;
    Robot::sphere_fk<width>(block,spheres);
    vamp::collision::Environment<float> empty, obstacle, forced;
    obstacle.spheres.emplace_back(.4f,.1f,.5f,.02f);
    forced.spheres.emplace_back(spheres.x[0].to_array()[0],spheres.y[0].to_array()[0],spheres.z[0].to_array()[0],.01f);
    for (const auto *env : {&empty,&obstacle,&forced})
      std::cout << Robot::fkcc<width>(vamp::collision::Environment<vamp::FloatVector<width>>(*env),block) << ' ';
    for (unsigned i=0;i<Robot::n_spheres;++i)
      std::cout << spheres.x[i].to_array()[0] << ' ' << spheres.y[i].to_array()[0] << ' ' << spheres.z[i].to_array()[0] << ' ' << spheres.r[i].to_array()[0] << ' ';
    auto t=Robot::eefk(q).matrix();
    for (int i=0;i<4;++i) for(int j=0;j<4;++j) std::cout << t(i,j) << ' ';
    std::cout << '\n';
  }
}
'''


def build(args,directory,lab,native):
    model,records,manifest=load_bundle(args['model_dir']);model.require_scalar_joints();directory=Path(directory)
    require_accepted_bundle(model,records,manifest,args['model_dir'])
    cls=args['class_name']
    if not re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,63}',cls):raise ValueError('class_name must be a C++ identifier (max 64 characters)')
    for name in model.links+[j['name'] for j in model.joints]:
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_./:\-]*',name):raise ValueError(f'Name not supported by codegen template: {name!r}')
    eef=args['end_effector']
    if eef not in model.links:raise ValueError('end_effector must be an existing link')
    pairs=exclusion_pairs(model,args.get('srdf'),args['exclusion_policy']);write_srdf(model,pairs,directory/'robot.srdf')
    model.write_spheres(records,directory/'robot_spheres.urdf')
    config=dict(name=cls,urdf=str(directory/'robot_spheres.urdf'),srdf=str(directory/'robot.srdf'),end_effector=eef,resolution=args['resolution'],template=str(lab/'vendor/cricket-src/resources/templates/fk_template.hh'),subtemplates=[dict(name='ccfk',template=str(lab/'vendor/cricket-src/resources/templates/ccfk_template.hh'))],output=str(directory/'robot.hh'))
    save(directory/'cricket.json',config);start=time.perf_counter();execute([lab/'vendor/cricket-src/build/fkcc_gen',directory/'cricket.json'],directory);codegen_s=time.perf_counter()-start
    header=(directory/'robot.hh').read_text();module=re.sub(r'(?<!^)(?=[A-Z])','_',cls).lower();header=header.replace('name = "'+cls.lower()+'"','name = "'+module+'"');(directory/'robot.hh').write_text(header);match=re.search(r'joint_names\s*=\s*\{([^}]+)\}',header)
    if not match:raise ValueError('Could not extract generated joint_names')
    names=re.findall(r'"([^"\\]+)"',match.group(1));expected=[j['name'] for j in model.independent]
    if set(names)!=set(expected) or len(names)!=len(expected):raise ValueError('Cricket joint representation differs from scalar input model')
    simulator=args.get('simulator_joint_order') or [j['name'] for j in model.active]
    if len(simulator)!=len(model.active) or set(simulator)!={j['name'] for j in model.active}:raise ValueError('simulator_joint_order must contain each physical active joint exactly once')
    mapping=dict(kernel_joint_order=names,urdf_joint_order=expected,simulator_joint_order=simulator,kernel_from_simulator_indices=[simulator.index(n) for n in names],simulator_from_kernel_indices=[names.index(model.coupling.mapping[n][0]) for n in simulator],simulator_multipliers=[model.coupling.mapping[n][1] for n in simulator],simulator_offsets=[model.coupling.mapping[n][2] for n in simulator])
    save(directory/'joint_order.json',mapping)
    source=HARNESS.replace('CLASS_NAME',cls);(directory/'collision_check.cpp').write_text(source)
    compiler=shutil.which('g++')
    if compiler is None:raise ValueError('g++ not found')
    command=[compiler,'-'+args['optimization'],'-std=c++17','-mavx2','-mfma','-mbmi2','-pthread','-Wno-ignored-attributes','-I',VAMP/'src/impl','-I',lab/'vendor/pdqsort','-I',native/'include/eigen3',VAMP/'src/impl/vamp/collision/scene.cc',directory/'collision_check.cpp','-o',directory/'collision_check']
    save(directory/'compile_command.json',list(map(str,command)));start=time.perf_counter();execute(command,directory);compile_s=time.perf_counter()-start
    joints={j['name']:j for j in model.active};rng=np.random.default_rng(31829);q=rng.uniform([joints[n]['lower'] for n in names],[joints[n]['upper'] for n in names],(args['validation_states'],len(names))).astype(np.float32)
    payload=str(len(q))+'\n'+'\n'.join(' '.join(map(str,row)) for row in q)+'\n';output=subprocess.run([str(directory/'collision_check')],input=payload,text=True,capture_output=True,check=True).stdout;actual=np.loadtxt(output.splitlines(),ndmin=2)
    sphere_count=sum(len(r['spheres']) for r in records)
    if actual.shape!=(len(q),3+4*sphere_count+16):raise ValueError('Invalid native validation output')
    labels=[r['link'] for r in records for _ in r['spheres']];allowed=np.array([[i<j and a!=b and frozenset((a,b)) not in pairs for j,b in enumerate(labels)] for i,a in enumerate(labels)])
    max_fk=0.;max_eef=0.;disagreements=0
    for i,state in enumerate(q):
        ts=model.fk(dict(zip(names,state)));spheres=[]
        for record in records:
            s=np.array(record['spheres']);t=ts[record['link']];spheres.extend(np.c_[s[:,:3]@t[:3,:3].T+t[:3,3],s[:,3]])
        spheres=np.array(spheres);got=actual[i,3:3+4*sphere_count].reshape(-1,4)
        distance=np.linalg.norm(spheres[:,None,:]-got[None,:,:],axis=2);ri,ci=linear_sum_assignment(distance);max_fk=max(max_fk,float(distance[ri,ci].max()));max_eef=max(max_eef,float(np.abs(actual[i,-16:].reshape(4,4)-ts[eef]).max()))
        self_hit=np.any((np.linalg.norm(spheres[:,None,:3]-spheres[None,:,:3],axis=2)<=spheres[:,None,3]+spheres[None,:,3])&allowed)
        obstacle=np.any(np.linalg.norm(spheres[:,:3]-[.4,.1,.5],axis=1)<=spheres[:,3]+.02)
        expected_flags=[not self_hit,not(self_hit or obstacle),False];disagreements+=int(not np.array_equal(actual[i,:3],expected_flags))
    if max_fk>2e-5 or max_eef>2e-5 or disagreements:raise ValueError(f'Native validation failed: FK={max_fk}, EEF={max_eef}, mismatches={disagreements}')
    result=dict(module_name=module,source_urdf_sha256=manifest['source']['urdf_sha256'],source_assets=manifest['source']['assets'],header=str(directory/'robot.hh'),executable=str(directory/'collision_check'),class_name=cls,joint_order=mapping,spheres=sphere_count,codegen_seconds=codegen_s,compile_seconds=compile_s,header_bytes=(directory/'robot.hh').stat().st_size,validation_states=len(q),max_sphere_fk_error_m=max_fk,max_eef_transform_error=max_eef,collision_disagreements=disagreements,empty_environment_valid_states=int(actual[:,0].sum()),source_spheres_sha256=manifest['spheres_sha256'],header_sha256=digest(directory/'robot.hh'),srdf_sha256=digest(directory/'robot.srdf'),scope='Standalone C++ FK/collision executable, no planner/Python/SAPIEN linkage. Existing installed VAMP Python modules are not modified.',warnings=['AVX2/FMA/BMI2 x86 target. Compilation validates scalar bounded joints only.','All-zero valid states often indicate adjacent contact exclusions require review; never automatically disable observed collisions.'] if not actual[:,0].any() else ['AVX2/FMA/BMI2 x86 target; collision harness does not enforce joint bounds on external stdin.'])
    save(directory/'build_report.json',result);return result
