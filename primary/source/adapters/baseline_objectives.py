"""Source-derived mathematical components, NOT complete B6/B7 adapters.

B6 source: arXiv:2606.04158v1 (Fisher EIG, AVaR, masks, consensus objective).
B7 source: arXiv:2605.20566v1 (smooth safety margin, hard safety/soft perception QP).
No benchmark may label these primitives alone as a completed published baseline.
"""
import numpy as np
from scipy import optimize,stats,special

def avar_clearance(position,means,isotropic_sigma,epsilon=.05):
    if not 0<epsilon<1:raise ValueError('epsilon must be inside (0,1)')
    distance=np.linalg.norm(np.asarray(means)-np.asarray(position),axis=-1)
    return distance-np.asarray(isotropic_sigma)*stats.norm.pdf(stats.norm.ppf(epsilon))/epsilon

def risk_mask(path,means,sigma,r_min=.2,beta1=1.,beta2=1.,epsilon=.05):
    means=np.asarray(means);mask=np.zeros(len(means),dtype=bool)
    for point in path:
        alpha=np.min(avar_clearance(point,means,sigma,epsilon))
        radius=r_min+beta1*np.exp(-beta2*alpha)
        mask|=np.linalg.norm(means-np.asarray(point),axis=1)<=radius
    return mask

def diagonal_fisher_eig(candidate_fisher,prior_fisher,mask,weights=None):
    a=np.asarray(candidate_fisher);b=np.asarray(prior_fisher)
    if a.shape!=b.shape or np.any(b<=0) or np.any(a<0):raise ValueError('Invalid Fisher diagonals')
    weight=np.ones(a.shape[0]) if weights is None else np.asarray(weights)
    return float(np.sum((a/b)*np.asarray(mask)[:,None]*weight[:,None]))

def consensus_admm(local_objectives,initial,bounds,rho=1.,max_iterations=200,tolerance=1e-5,gradient_delta=None,solver='L-BFGS-B'):
    """Maximize sum of local map objectives with copies of the team viewpoint vector."""
    z=np.asarray(initial,dtype=float);x=np.tile(z,(len(local_objectives),1));dual=np.zeros_like(x);history=[]
    for iteration in range(max_iterations):
        for i,f in enumerate(local_objectives):
            objective=lambda v:-f(v)+rho/2*np.sum((v-z+dual[i])**2)
            options={} if gradient_delta is None else {'eps':gradient_delta}
            if solver=='Powell':options={'xtol':1e-3,'ftol':1e-4,'maxiter':80}
            solution=optimize.minimize(objective,x[i],method=solver,bounds=bounds,options=options)
            if not solution.success:raise RuntimeError('Local ADMM solve failed: '+solution.message)
            x[i]=solution.x
        previous=z.copy();z=np.mean(x+dual,axis=0);dual+=x-z
        primal=float(np.linalg.norm(x-z));residual=float(rho*np.linalg.norm(z-previous))
        history.append({'iteration':iteration,'primal_residual':primal,'dual_residual':residual})
        if max(primal,residual)<tolerance:break
    return {'viewpoints':z,'converged':max(primal,residual)<tolerance,'history':history}

def smooth_safety_margin(clearances,beta=20.):
    return float(-special.logsumexp(-beta*np.asarray(clearances))/beta)

def safety_perception_qp(reference,safety_A,safety_b,perception_A,perception_b,bounds,weights=(1.,1.)):
    """Hard safety constraints and nonnegative quadratic perception slacks, paper Eq.2."""
    ref=np.asarray(reference);A=np.atleast_2d(safety_A);b=np.atleast_1d(safety_b)
    P=np.atleast_2d(perception_A);q=np.atleast_1d(perception_b);n=len(ref);k=len(q);weights=np.asarray(weights)
    if len(weights)!=k:raise ValueError('One weight per perception constraint required')
    objective=lambda v:.5*np.sum((v[:n]-ref)**2)+np.sum(weights*v[n:]**2)
    cons=[{'type':'ineq','fun':lambda v:A@v[:n]-b},{'type':'ineq','fun':lambda v:P@v[:n]+v[n:]-q}]
    initial=np.r_[ref,np.maximum(0,q-P@ref)]
    result=optimize.minimize(objective,initial,method='SLSQP',bounds=list(bounds)+[(0,None)]*k,constraints=cons,options={'ftol':1e-10,'maxiter':200})
    feasible=result.success and np.min(A@result.x[:n]-b)>=-1e-7 and np.min(P@result.x[:n]+result.x[n:]-q)>=-1e-7
    return {'feasible':bool(feasible),'control':result.x[:n],'slack':result.x[n:],'message':result.message}

def algebra_checks():
    rng=np.random.default_rng(17);draw=rng.normal(2.,.2,200000)
    threshold=np.quantile(draw,.05);mc=np.mean(draw[draw<threshold]);analytic=float(avar_clearance([0,0,0],[[2,0,0]],[.2])[0])
    result=consensus_admm([lambda x:-np.sum((x-1)**2),lambda x:-np.sum((x-3)**2)],[0.,0.],[(-5,5)]*2)
    qp=safety_perception_qp([1.,0.],[[-1.,0.]],[0.],[[1.,0.],[0.,1.]],[1.,.5],[(-1,1),(-1,1)])
    return {'evidence_class':'baseline_mathematical_components_only','avar_analytic':analytic,'avar_mc':float(mc),
        'avar_abs_error':abs(analytic-mc),'admm_consensus_error':float(np.linalg.norm(result['viewpoints']-2)),
        'qp_feasible':qp['feasible'],'qp_control':qp['control'].tolist(),'qp_slack':qp['slack'].tolist(),
        'full_baseline_fidelity':'PENDING_3DGS_RENDERING_FISHER_NATIVE_EXAMPLES_AND_HABITAT_ADAPTATION'}
if __name__=='__main__':
    import json
    print(json.dumps(algebra_checks(),indent=2))
