"""Prospective allocation simulation from actual paired pilot cluster contrasts.

Requires real pilot effects. Resamples complete scene vectors, including all
comparators/endpoints, and samples parameter uncertainty in a separate outer
bootstrap. Never treats three training seeds as three environmental episodes.
"""
import json
import numpy as np
from .confirmatory import contrast,holm

def prospective_power(pilot_scene_vectors,target_effects,scene_allocations=(20,30,40),trials=2000,seed=31415):
    values=np.asarray(pilot_scene_vectors,dtype=float)
    targets=np.asarray(target_effects,dtype=float)
    if values.ndim!=3 or values.shape[1:]!=(3,2):raise ValueError('Need measured [scene, comparator, endpoint] pilot vectors')
    if len(values)<8:raise ValueError('At least eight measured development scenes required')
    if targets.shape!=(3,2):raise ValueError('Prospectively specified meaningful effects required')
    rng=np.random.default_rng(seed);output=[]
    for scenes in scene_allocations:
        wins=[]
        for _ in range(trials):
            outer=values[rng.integers(len(values),size=len(values))]
            # Center to the scientific alternative; preserve between-endpoint/comparator dependence.
            centered=outer-outer.mean(axis=0)+targets
            draw=centered[rng.integers(len(centered),size=scenes)]
            p=[max(contrast(draw[:,i,0],direction='less')['p'],contrast(draw[:,i,1],margin=-.02,direction='greater')['p']) for i in range(3)]
            wins.append(all(x<=.05 for x in holm(p)))
        power=float(np.mean(wins));output.append({'scenes':scenes,'joint_family_power':power,'mc_se':float(np.sqrt(power*(1-power)/trials))})
    return {'allocations':output,'trials':trials,'seed':seed,'target_effects':targets.tolist(),
        'limitation':'Scene-level resampling power at pilot within-scene allocation. Additional episode counts require paired binary/seed/scene model, not simple scaling.'}
