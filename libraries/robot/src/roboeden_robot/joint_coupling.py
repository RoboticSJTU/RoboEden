"""Exact affine URDF mimic expansion; kernel coordinates remain independent."""
from __future__ import annotations
import math
import xml.etree.ElementTree as ET
import numpy as np

class JointCoupling:
    def __init__(self, urdf):
        root = ET.parse(urdf).getroot() if not isinstance(urdf, ET.Element) else urdf
        joints = {j.get('name'): j for j in root.findall('joint') if j.get('type') != 'fixed'}
        self.full_names = tuple(joints)
        self.independent_names = tuple(n for n,j in joints.items() if j.find('mimic') is None)
        self.mapping = {}
        def resolve(name, pending=()):
            if name in self.mapping: return self.mapping[name]
            if name in pending or name not in joints: raise ValueError('Invalid or cyclic mimic dependency')
            j=joints[name]; m=j.find('mimic')
            if j.get('type') not in ('revolute','prismatic'): raise ValueError('Bounded scalar joints required')
            limit=j.find('limit')
            if limit is None: raise ValueError('Finite joint limits required')
            lo,hi=float(limit.get('lower','nan')),float(limit.get('upper','nan'))
            if not math.isfinite(lo+hi) or lo>=hi: raise ValueError('Finite increasing joint limits required')
            if m is None: value=(name,1.,0.)
            else:
                source=m.get('joint')
                if source not in joints or joints[source].get('type') != j.get('type'):
                    raise ValueError('Mimic source must have matching scalar joint type')
                a,b=float(m.get('multiplier','1')),float(m.get('offset','0'))
                if not math.isfinite(a+b) or a==0: raise ValueError('Finite nonzero mimic multiplier required')
                src,c,d=resolve(source,(*pending,name));value=(src,a*c,a*d+b)
            self.mapping[name]=value;return value
        for n in joints:resolve(n)
        self.limits={}
        for n in self.independent_names:
            limit=joints[n].find('limit');self.limits[n]=[float(limit.get('lower')),float(limit.get('upper'))]
        for n,(src,a,b) in self.mapping.items():
            limit=joints[n].find('limit');v=sorted([(float(limit.get(k))-b)/a for k in ('lower','upper')])
            self.limits[src]=[max(self.limits[src][0],v[0]),min(self.limits[src][1],v[1])]
        if any(a>=b for a,b in self.limits.values()):raise ValueError('Mimic limits have no feasible interval')
        # Current Cricket kernels retain independent-source limits. Reject narrower
        # dependent limits until code generation can preserve the intersection.
        for n,(lo,hi) in self.limits.items():
            limit=joints[n].find('limit')
            if lo!=float(limit.get('lower')) or hi!=float(limit.get('upper')):
                raise ValueError('Mimic narrows source limits; explicit bounded kernel adaptation required')
    def expand(self, values):
        if set(values) not in (set(self.independent_names),set(self.full_names)):
            raise ValueError('Supply exactly independent joints or a complete consistent observation')
        out={n:values[src]*a+b for n,(src,a,b) in self.mapping.items()}
        for n in values:
            if not np.allclose(values[n],out[n],atol=1e-7,rtol=0):raise ValueError('Observation violates URDF mimic coupling: '+n)
        return out
    def tensor_parameters(self,names,kernel_names):
        return ([kernel_names.index(self.mapping[n][0]) for n in names],
                [self.mapping[n][1] for n in names],[self.mapping[n][2] for n in names])
