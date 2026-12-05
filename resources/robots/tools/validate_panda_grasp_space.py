"""Compare source, baseline and inscribed Panda grasp space using shared sections/probes."""
import argparse
import json
from pathlib import Path
import numpy as np
import trimesh
from robot_spheres_mcp.model import Model, save, sphere_gap
from robot_spheres_mcp.containment import validate_inner


def transformed(model, records, opening):
    joints = {joint['name']:(joint['lower']+joint['upper'])/2 for joint in model.active}
    joints.update(gripper0_finger_joint1=opening,gripper0_finger_joint2=-opening)
    frames = model.fk(joints)
    root_inverse = np.linalg.inv(frames['gripper0_right_gripper'])
    meshes, balls = [], []
    for geometry in model.geometries:
        mesh = geometry['mesh'].copy()
        mesh.apply_transform(root_inverse@frames[geometry['link']])
        meshes.append((geometry['link'],mesh))
    for row in records:
        matrix = root_inverse@frames[row['link']]
        spheres = np.array(row['spheres'])
        balls.append((row['link'],np.c_[spheres[:,:3]@matrix[:3,:3].T+matrix[:3,3],spheres[:,3]]))
    return meshes,balls


def mesh_aperture(meshes):
    limits = []
    for _,mesh in meshes:
        clipped = mesh.copy()
        for axis,low,high in [(1,-.005,.005),(2,.08,.10)]:
            normal = np.eye(3)[axis]
            clipped = clipped.slice_plane(normal*low,normal)
            clipped = clipped.slice_plane(normal*high,-normal)
        if len(clipped.vertices):
            low,high = clipped.bounds[:,0]
            limits.append(max(0,low,-high))
    return 2*min(limits) if limits else None


def sphere_aperture(balls):
    spheres = np.concatenate([values for _,values in balls])
    delta = np.maximum(np.maximum([-.005,.08]-spheres[:,1:3],spheres[:,1:3]-[.005,.10]),0)
    radius_squared = spheres[:,3]**2-np.sum(delta**2,axis=1)
    selected = radius_squared >= 0
    return float(2*max(0,np.min(np.abs(spheres[selected,0])-np.sqrt(radius_squared[selected]))))


def compare(model, baseline, candidate, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    links = [row['link'] for row in candidate if row['link'].startswith('gripper0_')]
    report = dict(containment=validate_inner(model,candidate,links,.00001),aperture=[],probes=[],
                  protocol=dict(y_slab_m=[-.005,.005],z_slab_m=[.08,.10],seed=20261014,
                                description='Maximum centered box width over the entire y/z slab, all robot links included.'))
    rng = np.random.default_rng(20261014)
    for opening in np.linspace(0,.04,9):
        meshes,old = transformed(model,baseline,float(opening))
        _,new = transformed(model,candidate,float(opening))
        source_width = mesh_aperture(meshes)
        new_width = sphere_aperture(new)
        report['aperture'].append(dict(joint_opening_m=float(opening),source_m=source_width,
                                       baseline_m=sphere_aperture(old),inner_m=new_width))
        if new_width+1e-8 < source_width:
            raise ValueError('Full assembly spheres reduced the original grasp aperture')
        points = rng.uniform([-.05,-.012,.065],[.05,.012,.11],size=(20000,3))
        truth = np.zeros(len(points),dtype=bool)
        for _,mesh in meshes:
            if mesh.is_watertight:
                truth |= mesh.contains(points)
            elif np.all(mesh.bounds[1] >= [-.05,-.012,.065]) and np.all(mesh.bounds[0] <= [.05,.012,.11]):
                raise ValueError('Open source mesh overlaps the probe region; a solid reference is required')
        old_hit = sphere_gap(points,np.concatenate([values for _,values in old])) <= 0
        new_hit = sphere_gap(points,np.concatenate([values for _,values in new])) <= 0
        result = dict(joint_opening_m=float(opening),samples=len(points),source_free=int((~truth).sum()),
                      baseline_false_positives=int((~truth&old_hit).sum()),inner_false_positives=int((~truth&new_hit).sum()),
                      baseline_false_negatives=int((truth&~old_hit).sum()),inner_false_negatives=int((truth&~new_hit).sum()))
        report['probes'].append(result)
        if result['inner_false_positives']:
            raise ValueError(result)
    meshes,old = transformed(model,baseline,.04)
    _,new = transformed(model,candidate,.04)
    palm = next(mesh for name,mesh in meshes if name == 'gripper0_right_gripper')
    clipped = palm
    for axis,low,high in [(0,-.015,.015),(1,-.005,.005)]:
        normal = np.eye(3)[axis]
        clipped = clipped.slice_plane(normal*low,normal).slice_plane(normal*high,-normal)
    report['palm_approach'] = dict(source_max_z_m=float(clipped.bounds[1,2]))
    for label,balls in [('baseline',old),('inner',new)]:
        spheres = next(values for name,values in balls if name == 'gripper0_right_gripper')
        delta = np.maximum(np.maximum([-.015,-.005]-spheres[:,:2],spheres[:,:2]-[.015,.005]),0)
        squared = spheres[:,3]**2-np.sum(delta**2,axis=1)
        selected = squared >= 0
        report['palm_approach'][label+'_max_z_m'] = float(np.max(spheres[selected,2]+np.sqrt(squared[selected])))
    figure,axes = plt.subplots(1,2,figsize=(11,6),sharex=True,sharey=True)
    for axis,balls,title in zip(axes,[old,new],['Baseline outer spheres','Inscribed grasping spheres']):
        for name,mesh in meshes:
            if not name.startswith('gripper0_'):
                continue
            section = mesh.section(plane_origin=[0,0,0],plane_normal=[0,1,0])
            if section is not None:
                for line in section.discrete:
                    axis.plot(line[:,0]*1000,line[:,2]*1000,'k-',lw=1)
        for name,values in balls:
            if not name.startswith('gripper0_'):
                continue
            for sphere in values:
                if abs(sphere[1]) < sphere[3]:
                    axis.add_patch(Circle(sphere[[0,2]]*1000,np.sqrt(sphere[3]**2-sphere[1]**2)*1000,color='#168399',alpha=.25))
        axis.set(xlim=(-110,110),ylim=(-35,120),xlabel='X (mm)',ylabel='Z (mm)',title=title,aspect='equal')
        axis.grid(alpha=.2)
    figure.tight_layout()
    figure.savefig(output/'grasp_space.png',dpi=160)
    plt.close(figure)
    save(output/'grasp_space.json',report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    model = Model(Path(__file__).resolve().parents[1]/'libero_panda/robot.urdf')
    args.output.mkdir(parents=True,exist_ok=True)
    report = compare(model,json.loads(args.baseline.read_text()),json.loads(args.candidate.read_text()),args.output)
    print(json.dumps({key:value for key,value in report.items() if key != 'containment'},indent=2))


if __name__ == '__main__':
    main()
