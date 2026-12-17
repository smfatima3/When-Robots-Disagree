"""Evaluator-only sampled geometry metrics; never used by the online policy.

Clearance is sampled with 24 horizontal rays at three body heights, not an
exact mesh minimum. Occupancy is scored against the preceding control tick's
belief using independent simulator rays in world coordinates.
"""
import math
import numpy as np


class GeometryMetrics:
    def __init__(self, world):
        self.world = world
        self.minimum = 2.
        self.near_entries = 0
        self.was_near = [False] * len(world.robots)
        self.samples = 0
        self.brier = self.nll = 0.
        self.occupied = self.false_free = 0
        self.last_t = -1.

    def sample(self, beliefs, contacts):
        import habitat_sim
        import magnum as mn
        now = self.world.clock()
        if now - self.last_t < .2 - 1e-6:
            return None
        self.last_t = now
        result = []
        for i, body in enumerate(self.world.robots):
            nearest = 2.
            center = np.asarray(body.translation, dtype=float)
            labels = []
            for height in [-.12, 0., .18]:
                for k in range(24):
                    angle = 2 * math.pi * k / 24
                    direction = mn.Vector3(math.cos(angle), 0, math.sin(angle))
                    origin = mn.Vector3(*(center + [0, height, 0]))
                    hits = [h for h in self.world.sim.cast_ray(habitat_sim.geo.Ray(origin, direction), max_distance=2.5, buffer_distance=0.).hits
                            if h.object_id != body.object_id and abs(h.normal.y) < .9]
                    hit = min(hits, key=lambda h: h.ray_distance) if hits else None
                    local = np.asarray(body.rotation.inverted().transform_vector(direction))
                    boundary = min(.2 / max(abs(local[0]), 1e-9), .25 / max(abs(local[1]), 1e-9), .2 / max(abs(local[2]), 1e-9))
                    ray_distance = float(hit.ray_distance) if hit else 2.5
                    nearest = min(nearest, max(0., ray_distance - boundary))
                    if height == 0.:
                        # Free samples stop one grid cell before the surface.
                        for d in np.arange(boundary + .15, min(ray_distance - .1, 2.), .2):
                            labels.append((center[[0, 2]] + d * np.asarray(direction)[[0, 2]], 0))
                        if hit is not None:
                            labels.append((np.asarray(hit.point)[[0, 2]], 1))
            collided = any(c['prohibited'] and body.object_id in [c['a'], c['b']] for c in contacts)
            if collided:
                nearest = 0.
            near = bool(0 < nearest < .1 and not collided)
            self.near_entries += int(near and not self.was_near[i])
            self.was_near[i] = near
            self.minimum = min(self.minimum, nearest)
            n = 0;score_records=[]
            if beliefs:
                belief = beliefs[i]
                for point, label in labels:
                    cell = belief.cell(point)
                    if not belief.valid(cell):
                        continue
                    p = float(1 / (1 + np.exp(-belief.log_odds[cell])))
                    self.brier += (p - label) ** 2
                    self.nll -= label * math.log(max(p, 1e-9)) + (1 - label) * math.log(max(1-p, 1e-9))
                    self.occupied += label
                    self.false_free += int(label == 1 and p < .35)
                    self.samples += 1
                    n += 1
                    score_records.append({'point_xz':point.tolist(),'occupied':label,'predicted_occupied':p})
            result.append({'robot': i, 'sampled_clearance_m': nearest, 'near_miss': near,
                           'occupancy_labels': n, 'belief_scope': 'preceding control tick','scores':score_records})
        return result

    def summary(self):
        return {'minimum_sampled_clearance_m': self.minimum, 'near_miss_entries': self.near_entries,
                'clearance_scope': '24 horizontal rays at 3 body heights, 5Hz, capped 2m; not exact mesh minimum',
                'occupancy_brier': self.brier / self.samples if self.samples else None,
                'occupancy_nll': self.nll / self.samples if self.samples else None,
                'occupancy_label_count': self.samples, 'occupied_label_count': self.occupied,
                'false_free_rate': self.false_free / self.occupied if self.occupied else None,
                'visual_metric_scope': 'sensor-derived map against evaluator-only ray occupancy; no semantic label accuracy claim'}


def ground_se3(belief, response, depth, pose, info):
    """Project valid boxes through their captured RGB-D estimated SE(3) pose."""
    rotation = np.asarray(info['estimated_camera_world_rotation'])
    body = np.array([pose[0], info['estimated_body_height'], pose[1]])
    camera = body + rotation @ np.array([0., -.75, 0.])
    h, w = depth.shape
    updates = []
    for item in response.get('valid_boxes', []):
        x0, y0, x1, y1 = item['bbox_xyxy']
        u, v = int((x0+x1)/2), int((y0+y1)/2)
        patch = depth[max(0,v-2):min(h,v+3),max(0,u-2):min(w,u+3)]
        good = patch[np.isfinite(patch) & (patch > .35) & (patch < 8)]
        if not len(good):
            continue
        d = float(np.median(good))
        point = camera + rotation @ np.array([(u-(w-1)/2)*d/(w/2), (v-(h-1)/2)*d/(w/2), d])
        cell = belief.cell(point[[0,2]])
        if belief.valid(cell):
            before = float(belief.log_odds[cell]);belief.log_odds[cell] = min(4., before+.8)
            updates.append({'label':item['label'], 'estimated_point_xyz':point.tolist(), 'cell':list(map(int,cell)),
                            'before':before, 'after':float(belief.log_odds[cell]), 'calibrated':False})
    return updates
