"""Deliberate inside/outside rim-wall pinches with observed wall insertion."""
import numpy as np
from .mug_geometry import fit_mug_axis


def mug_rim_candidates(snapshot, points, descriptor, settings):
    points = np.asarray(points)
    up = snapshot.T_world_root[:3,:3].T @ np.array([0.,0.,1.])
    sweep = descriptor['sweep']
    extents, offset = np.asarray(sweep['extents_open']), np.asarray(sweep['offset_open'])
    fit = fit_mug_axis(points, up, extents[0], settings['rim_fit_tolerance_m'])
    info = dict(policy='observed_inner_outer_rim_wall', input_points=len(points), rejected={})
    if fit is None:
        info['reason'] = 'rim_axis_not_found'
        return np.empty((0,4,4)), np.empty(0), [], info
    info.update(axis_center_root=fit['center'].tolist(), radius_m=fit['radius'], circle_inliers=fit['inliers'], open_inner_finger_radial_m=fit['radius']-extents[0]/2)
    low, high = offset-extents/2, offset+extents/2
    poses, scores, sources, accepted = [], [], [], []
    def reject(reason):
        info['rejected'][reason] = info['rejected'].get(reason,0)+1
    for insertion in settings['rim_insertions_m']:
        if insertion >= fit['top']-fit['bottom']-0.01:
            reject('insertion_exceeds_observed_height'); continue
        for angle in np.linspace(0,2*np.pi,settings['rim_azimuth_samples'],endpoint=False):
            x = fit['axes'] @ np.array([np.cos(angle),np.sin(angle)])
            z = -up
            rotation = np.column_stack((x,np.cross(z,x),z))
            translation = fit['center']+fit['radius']*x+up*(fit['top']-insertion+sweep['fingertip_depth'])
            local = (points-translation)@rotation
            slab = local[np.all((local>=low)&(local<=high),axis=1)]
            if len(slab)<6:
                reject('sparse_wall'); continue
            inner, outer = np.count_nonzero(slab[:,0]<-0.001), np.count_nonzero(slab[:,0]>0.001)
            if min(inner,outer)<2:
                reject('unpaired_wall'); continue
            span = np.ptp(slab[:,0])
            if span > settings['rim_max_wall_span_m']:
                reject('handle_or_broad_contact'); continue
            vertical = np.ptp(slab[:,2])
            pose=np.eye(4);pose[:3,:3]=rotation;pose[:3,3]=translation
            poses.append(pose)
            scores.append(min(inner,outer)/max(inner,outer)+min(vertical/0.04,1)+0.2*min(len(slab)/50,1))
            sources.append(dict(camera_id='observed_rim_geometry',index=len(poses)-1))
            accepted.append(dict(insertion_m=insertion,azimuth_deg=float(np.degrees(angle)),wall_span_m=float(span),vertical_contact_span_m=float(vertical),inner_points=int(inner),outer_points=int(outer)))
    info['accepted']=accepted
    return np.asarray(poses).reshape(-1,4,4),np.asarray(scores),sources,info
