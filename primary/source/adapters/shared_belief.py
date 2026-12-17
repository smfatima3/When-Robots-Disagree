"""Provenance-preserving development belief interventions; no evaluator input."""
import copy
import hashlib
import json
import math
import numpy as np
from .common_navigation import SensorBelief


class SharedBelief:
    def __init__(self, anchor):
        self.map = SensorBelief(anchor)
        self.records = []
        self.hypotheses = []
        self.disputed_cells = []
        self.seen = set()

    def observe(self, depth, pose, robot, image_hash, capture, delivery):
        key=(robot,image_hash,float(capture))
        if key in self.seen:return
        self.seen.add(key)
        self.map.update(depth, pose, robot, image_hash, capture)
        self.records.append(dict(source_robot=robot, image_sha256=image_hash,
            capture_time_s=capture, delivery_time_s=delivery,
            estimated_pose=list(map(float, pose)), pose_uncertainty='uncalibrated_rgbd_or_command_prediction',
            transform='camera depth to world xz using estimated SE(2)',
            lineage=[image_hash], intervention=None))

    def select_region(self, pose, goal, irrelevant=False):
        """Deterministic sensor-only selection, before any branch outcome."""
        cells=np.argwhere(self.map.log_odds > .5)
        if not len(cells): return None
        points=self.map.origin+(cells+.5)*self.map.resolution
        relative=points-np.asarray(pose[:2]); distances=np.linalg.norm(relative,axis=1)
        delta=np.asarray(goal)-pose[:2]; length=np.linalg.norm(delta)
        direction=delta/max(length,1e-8)
        along=relative@direction; lateral=np.abs(relative[:,0]*direction[1]-relative[:,1]*direction[0])
        eligible=(distances>.45)&(distances<3.5)&(along>0)
        score=distances+4*lateral if not irrelevant else distances-2*lateral
        if not eligible.any(): return None
        idx=np.flatnonzero(eligible)[np.argmin(score[eligible])]
        return points[idx]

    def intervene(self, reference, center, condition, branch):
        """Explicitly synthetic evidence corruption; never presented as raw sensing.

        Both hypotheses retain the real originating frame lineage. They are
        competing versions of the same evidence, not independent observations.
        The development fusion rule takes their mean once, so duplicates do not
        create artificial certainty. This is not the calibrated B3 or SafeBelief.
        """
        if center is None: return {'applicable':False,'reason':'no_sensor_supported_occupied_region'}
        xx,zz=np.indices(reference.shape)
        coordinates=self.map.origin+np.stack([xx+.5,zz+.5],axis=-1)*self.map.resolution
        mask=(np.linalg.norm(coordinates-center,axis=-1)<=.4)&(reference>.5)
        self.disputed_cells=np.argwhere(mask).tolist()
        original=reference[mask].copy()
        first=original.copy();second=original.copy()
        if condition=='confidently_wrong_agreement' and branch not in ['consistent','corrected']:first=-original;second=-original
        elif condition!='clean_agreement' and branch in ['conflicting','fresh','wait','failed']:
            second=-original
        if branch=='corrected':first=original;second=original
        self.map.log_odds[mask]=(first+second)/2
        self.hypotheses=[{'version':'original_or_controlled_wrong','values':first.tolist()},
                         {'version':'controlled_alternative','values':second.tolist()}]
        return {'applicable':True,'condition':condition,'branch':branch,'center_xz':center.tolist(),
            'cells':self.disputed_cells,'reference':original.tolist(),'hypotheses':copy.deepcopy(self.hypotheses),
            'fused':self.map.log_odds[mask].tolist(),'lineage':copy.deepcopy(self.records),
            'synthetic_intervention':True,'independent_sources':False,
            'fusion':'equal competing hypotheses, one correlated evidence group'}

    def select_route_region(self,pose,goal,irrelevant=False):
        cells=np.argwhere(self.map.log_odds>.5)
        if not len(cells):return None
        points=self.map.origin+(cells+.5)*self.map.resolution
        d=np.asarray(goal)-pose[:2];length=np.linalg.norm(d);unit=d/max(length,1e-8)
        rel=points-pose[:2];along=rel@unit;lateral=np.abs(rel[:,0]*unit[1]-rel[:,1]*unit[0])
        eligible=(along>.45)&(along<length-.3)&(lateral>.7 if irrelevant else lateral<.4)
        if not eligible.any():return None
        score=np.abs(along-length/2)+lateral*(.1 if irrelevant else 2)
        index=np.flatnonzero(eligible)[np.argmin(score[eligible])]
        return points[index]

    def digest(self):return hashlib.sha256(self.map.log_odds.tobytes()).hexdigest()

    def action_risk(self, path):
        cells=[self.map.cell(p) for p in path]
        disputed=set(map(tuple,self.disputed_cells))
        touched=sum(any((c[0]+dx,c[1]+dz) in disputed for dx in range(-3,4) for dz in range(-3,4)) for c in cells)
        return {'disputed_footprint_intersections':touched,'path_cells':len(cells),
                'disagreement_l1':float(np.abs(np.array(self.hypotheses[0]['values'])-np.array(self.hypotheses[1]['values'])).sum()) if self.hypotheses else 0.}
