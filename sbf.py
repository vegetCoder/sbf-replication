"""Cached ball-feature forests; scalar X, Euclidean/isometric or spherical Y.

The R companion retains the wider metric-predictor and shape interfaces.
Independent RNG streams pair resamples and coordinate choices across methods.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import dataclass
import hashlib
import time
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit


def rng_for(seed,*keys):
    """Create a reproducible random stream for one fit/tree/path task."""
    return np.random.default_rng(np.random.SeedSequence([int(seed),*map(int,keys)]))


def distances(a,b,geometry='euclidean'):
    """Pairwise distances for Euclidean/isometric coordinates or the unit sphere."""
    a,b=np.atleast_2d(a),np.atleast_2d(b)
    if geometry=='sphere':return np.arccos(np.clip(a@b.T,-1,1))
    if geometry!='euclidean':raise ValueError('Use euclidean/isometric coordinates or sphere.')
    return cdist(a,b)


def point_distances(a,b,geometry='euclidean'):
    """Rowwise response distances; rows of a and b are paired."""
    if geometry=='sphere':return np.arccos(np.clip(np.sum(a*b,axis=-1),-1,1))
    return np.linalg.norm(a-b,axis=-1)


@dataclass
class Bank:
    """Fixed ordered reference pairs. ref_size is r; Q is m in the paper.

    Sampled pairs use replacement, including diagonal pairs. Their count is
    unrestricted by leaf size or r**2; complete enumeration uses exactly r**2.
    """
    reference: np.ndarray
    pairs: np.ndarray
    h: float|None
    geometry: str
    centers: np.ndarray
    center_index: np.ndarray
    radii: np.ndarray

    @classmethod
    def make(cls,reference,h=.2,geometry='euclidean',Q=128,seed=0,complete=False,pairs=None):
        ref=np.asarray(reference,dtype=float)
        if ref.ndim==1:ref=ref[:,None]
        if ref.ndim!=2 or not len(ref) or not np.isfinite(ref).all():raise ValueError('Invalid references.')
        if h is not None and (not np.isfinite(h) or h<=0):raise ValueError('h>0, or None for hard balls.')
        if geometry not in ('euclidean','sphere'):raise ValueError('Invalid geometry.')
        if geometry=='sphere' and not np.allclose(np.linalg.norm(ref,axis=1),1,atol=1e-7):raise ValueError('Nonunit sphere reference.')
        r=len(ref)  # Number of reference objects, not the random-pair budget.
        if pairs is None:
            if complete:pairs=np.column_stack([np.tile(np.arange(r),r),np.repeat(np.arange(r),r)])
            else:
                if int(Q)!=Q or Q<1:raise ValueError('Invalid Q.')
                pairs=rng_for(seed).integers(r,size=(int(Q),2))
        pairs=np.asarray(pairs)
        if pairs.ndim!=2 or pairs.shape[1]!=2 or not len(pairs) or np.any(pairs!=pairs.astype(int)) or pairs.min()<0 or pairs.max()>=r:raise ValueError('Invalid pair indices.')
        pairs=pairs.astype(int); ids,inv=np.unique(pairs[:,0],return_inverse=True)
        if h is None and geometry == 'euclidean':
            # Use the query kernel for defining endpoints, evaluating only the
            # requested pairs even for a sparse bank with many references.
            radii = np.empty(len(pairs))
            order = np.argsort(inv, kind='stable')
            for group in np.split(order, np.flatnonzero(np.diff(inv[order])) + 1):
                center = pairs[group[0], 0]
                radii[group] = distances(ref[pairs[group, 1]], ref[center])[:, 0]
        else:
            radii=point_distances(ref[pairs[:,0]],ref[pairs[:,1]],geometry)
        return cls(ref.copy(),pairs.copy(),h,geometry,ref[ids],inv,radii)

    @property
    def Q(self):return len(self.pairs)

    @property
    def signature(self):return hashlib.sha256(self.reference.tobytes()+self.pairs.tobytes()).hexdigest()[:16]

    def features(self,y):
        """Rows are responses; columns are the fixed bank's Q ball features."""
        y=np.atleast_2d(y)
        if self.h is None and self.geometry=='sphere':
            # acos amplifies roundoff near zero. The equivalent cosine comparison
            # preserves closed-ball endpoints with a specified floating tolerance.
            co=np.clip(y@self.centers.T,-1,1)[:,self.center_index]
            return (co>=np.cos(self.radii)[None,:]-64*np.finfo(float).eps).astype(float)
        z=self.radii[None,:]-distances(np.atleast_2d(y),self.centers,self.geometry)[:,self.center_index]
        return (z>=0).astype(float) if self.h is None else expit(z/self.h)

    def objective(self,y,target,gradient=False):
        """Feature-centroid objective and its coordinate/tangent gradient."""
        y=np.asarray(y,dtype=float); target=np.asarray(target,dtype=float)
        if target.shape!=(self.Q,):raise ValueError('Invalid target.')
        if gradient and self.h is None:raise ValueError('Hard-ball objective has no supported gradient.')
        if self.h is None:
            f=self.features(y[None,:])[0]
            return float(np.mean((f-target)**2)/2)
        d=distances(y[None,:],self.centers,self.geometry)[0]; z=self.radii-d[self.center_index]
        f=(z>=0).astype(float) if self.h is None else expit(z/self.h)
        r=f-target; value=float(np.mean(r*r)/2)
        if not gradient:return value
        w=np.bincount(self.center_index,weights=-r*f*(1-f)/(self.h*self.Q),minlength=len(self.centers))
        if self.geometry=='sphere':
            co=np.clip(self.centers@y,-1,1); den=np.sqrt(np.maximum(0,1-co*co))
            gd=(co[:,None]*y-self.centers)/np.maximum(den[:,None],1e-12); gd[den<1e-10]=0
        else:
            gd=(y-self.centers)/np.maximum(d[:,None],1e-12); gd[d<1e-12]=0
        g=w@gd
        if self.geometry=='sphere':g-=y*np.dot(y,g)
        return value,g


def gain(F,left):
    """Squared feature-mean separation using one common bank for both children."""
    left=np.asarray(left,dtype=bool); p=left.mean()
    if p<=0 or p>=1:return -np.inf
    return float(p*(1-p)*np.mean((F[left].mean(0)-F[~left].mean(0))**2))


def score_curve(x,F,min_leaf=5):
    """One sort, one prefix scan; all distinct feasible thresholds are evaluated."""
    x=np.asarray(x); F=np.asarray(F); order=np.argsort(x,kind='stable'); xs=x[order]; n=len(x)
    k=np.arange(1,n); k=k[(xs[:-1]<xs[1:])&(k>=min_leaf)&(n-k>=min_leaf)]
    if not len(k):return np.empty(0),np.empty(0)
    a=np.cumsum(F[order],axis=0); total=a[-1]; sums=a[k-1]
    delta=sums/k[:,None]-(total-sums)/(n-k)[:,None]
    scores=np.mean(delta*delta,axis=1)*(k/n)*(1-k/n)
    cuts=xs[k-1]/2+xs[k]/2; cuts=np.where(cuts<=xs[k-1],xs[k],cuts)
    return cuts,scores


def _better_gain(value, best):
    return value > best + 8*np.finfo(float).eps*max(abs(value), abs(best))


def frechet_batch(a,geometry,max_iter=100,tol=1e-8):
    """Exact arithmetic mean in isometric coordinates; Armijo Karcher mean on S^2."""
    a=np.asarray(a,dtype=float)
    if geometry=='euclidean':return a.mean(1)
    y=a.mean(1); norm=np.linalg.norm(y,axis=1)
    y=np.where((norm>1e-12)[:,None],y/np.maximum(norm[:,None],1e-12),a[:,0])
    for i in np.flatnonzero(norm <= 1e-12):
        # At a cancelling resultant the first observation can be a cut locus.
        # Try a perpendicular start and retain it only for a smaller objective.
        if a.shape[2] > 1:
            pole = y[i]
            axis = np.eye(1, len(pole), np.argmin(abs(pole))).ravel()
            tangent = axis - np.dot(axis, pole)*pole
            tangent /= np.linalg.norm(tangent)
            candidates = np.stack([pole, tangent, -tangent])
            loss = np.mean(distances(a[i], candidates, 'sphere')**2, axis=0)
            y[i] = candidates[np.argmin(loss)]
    for _ in range(max_iter):
        co=np.clip(np.einsum('mbd,md->mb',a,y),-1,1); theta=np.arccos(co)
        den=np.sqrt(np.maximum(0,1-co*co)); w=np.divide(theta,den,out=np.ones_like(theta),where=den>1e-10)
        v=np.mean(w[:,:,None]*(a-co[:,:,None]*y[:,None,:]),axis=1);v-=np.sum(v*y,axis=1)[:,None]*y
        norm=np.linalg.norm(v,axis=1); active=norm>=tol
        if not active.any():break
        old=np.mean(theta**2,axis=1); steps=np.ones(len(y)); newy=y.copy()
        for _ in range(28):
            nv=norm*steps
            z=np.cos(nv)[:,None]*y+np.sinc(nv/np.pi)[:,None]*steps[:,None]*v
            z/=np.linalg.norm(z,axis=1)[:,None]
            obj=np.mean(np.arccos(np.clip(np.einsum('mbd,md->mb',a,z),-1,1))**2,axis=1)
            accept=active&(obj<=old-1e-4*steps*norm**2)
            newy[accept]=z[accept];active[accept]=False
            if not active.any():break
            steps[active]*=.5
        move=np.max(np.linalg.norm(newy-y,axis=1));y=newy
        if move<tol:break
    return y


def frechet_mean(a,geometry):return frechet_batch(np.asarray(a)[None,:,:],geometry)[0]


def project(y,bank,bounds):
    """Keep an iterate on the unit sphere or inside its coordinate box."""
    if bank.geometry=='sphere':
        z=np.linalg.norm(y)
        if z<1e-12:raise ValueError('Zero spherical start.')
        return y/z
    return y if bounds is None else np.clip(y,bounds[0],bounds[1])


def _integer(value, name, minimum=1):
    """Reject fractional controls instead of silently truncating them."""
    if not np.isscalar(value) or not np.isfinite(value) or value != int(value) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _bounds(bounds, dimension):
    """Validate a compact coordinate box; degenerate coordinates are allowed."""
    if bounds is None:
        return None
    if len(bounds) != 2:
        raise ValueError("bounds must be (lower, upper).")
    lower, upper = (np.asarray(x, dtype=float) for x in bounds)
    if lower.shape != (dimension,) or upper.shape != (dimension,):
        raise ValueError("bounds must match the response coordinate dimension.")
    if not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(lower > upper):
        raise ValueError("Invalid finite bounds.")
    return lower, upper


def solve(target, bank, *, starts=None, bounds=None, max_iter=150,
          n_starts=3, tol=1e-7, seed=0, step=None, max_backtracks=40, solver_scale=None):
    """Minimize a fixed feature-centroid objective by continuous gradient steps.

    ``starts`` supplies warm starts. ``n_starts`` adds that many random starts
    with full support on the coordinate box or unit sphere; it is NOT a number
    of dictionary candidates. Every start runs the same projected/retracted
    gradient algorithm. ``n_starts=0`` uses only the supplied warm starts.

    The bank and target remain fixed. Accepted steps decrease the objective;
    the best endpoint (including an unmodified start) is returned. Diagnostics
    describe a numerical run, not an unconditional global-optimum certificate.
    """
    if bank.h is None:
        raise ValueError("Continuous prediction requires a positive sigmoid bandwidth.")
    max_iter = _integer(max_iter, "max_iter")
    n_starts = _integer(n_starts, "n_starts", 0)
    max_backtracks = _integer(max_backtracks, "max_backtracks")
    seed = _integer(seed, "seed", 0)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive.")
    if solver_scale is not None and (not np.isfinite(solver_scale) or solver_scale <= 0):
        raise ValueError("solver_scale must be finite and positive.")
    target = np.asarray(target, dtype=float)
    if target.shape != (bank.Q,) or not np.isfinite(target).all():
        raise ValueError("Invalid target feature centroid.")
    if np.any((target < 0) | (target > 1)):
        raise ValueError("A feature centroid must lie in [0, 1].")
    dimension = bank.reference.shape[1]
    bounds = _bounds(bounds, dimension)
    initial = []
    if starts is not None:
        supplied = np.atleast_2d(np.asarray(starts, dtype=float))
        if supplied.shape[1] != dimension or not np.isfinite(supplied).all():
            raise ValueError("Invalid start coordinates.")
        initial.extend(supplied)
    rng = rng_for(seed, 70)
    if n_starts:
        if bank.geometry == 'sphere':
            random = rng.normal(size=(n_starts, dimension))
            random /= np.linalg.norm(random, axis=1)[:, None]
        else:
            if bounds is None:
                raise ValueError("Random starts need finite bounds for the Euclidean domain.")
            random = rng.uniform(bounds[0], bounds[1], size=(n_starts, dimension))
        initial.extend(random)
    if not initial:
        raise ValueError("Supply a start or request random starts.")
    maxstep = max(1., 128 * bank.h**2) if step is None else float(step)
    if not np.isfinite(maxstep) or maxstep <= 0:
        raise ValueError("step must be finite and positive.")
    runs = []
    best = None
    def scaled_residual(point, gradient):
        if bank.geometry == 'sphere':
            return float(solver_scale * np.linalg.norm(gradient))
        projected = project(point - solver_scale**2 * gradient, bank, bounds)
        return float(np.linalg.norm(point - projected) / solver_scale)

    def stopping_status(point):
        if bank.geometry == 'sphere':
            singular = np.any(1 - np.abs(bank.centers @ point) <= 8*np.finfo(float).eps)
        else:
            singular = np.any(np.linalg.norm(bank.centers - point, axis=1) < 1e-12)
        return 'distance_singularity' if singular else 'first_order_tolerance'

    for init in initial:
        y = project(np.asarray(init, dtype=float).copy(), bank, bounds)
        value = bank.objective(y, target)
        trace = [value]
        status = 'max_iter'
        trial_step = maxstep
        initial_residual = None
        for _ in range(max_iter):
            _, gradient = bank.objective(y, target, True)
            # The distance gradient is singular at centers/cut loci. Its zero
            # convention is logged as a diagnostic, never as proof of optimality.
            if solver_scale is not None:
                residual = scaled_residual(y, gradient)
                if initial_residual is None:
                    initial_residual = residual
                    threshold = max(1e-6, .01 * residual)
                if residual <= threshold:
                    status = stopping_status(y)
                    break
            elif (np.linalg.norm(gradient) if bank.geometry == 'sphere'
                  else np.linalg.norm(y - project(y-gradient, bank, bounds))) < tol:
                status = 'stationary_or_nonsmooth'
                break
            trial = trial_step
            accepted = False
            for _ in range(max_backtracks):
                z = project(y - trial * gradient, bank, bounds)
                move = z-y
                new = bank.objective(z, target)
                decrease = (trial * np.dot(gradient, gradient) if bank.geometry == 'sphere'
                            else np.dot(move, move)/trial)
                if np.dot(move, move) > 0 and new <= value - 1e-4 * decrease:
                    accepted = True
                    break
                trial *= .5
            if not accepted:
                status = 'line_search_stalled'
                break
            y, value = z, new
            trace.append(value)
            trial_step = min(maxstep, 2*trial)
            if np.linalg.norm(move) < tol:
                status = 'small_step'
                break
        run = dict(initial_value=trace[0], value=float(value), trace=trace,
                   iterations=len(trace)-1, status=status)
        if solver_scale is not None:
            residual = scaled_residual(y, bank.objective(y, target, True)[1])
            if residual <= threshold:
                run['status'] = stopping_status(y)
            run.update(initial_residual=initial_residual, final_residual=residual,
                       stopping_threshold=threshold)
        runs.append(run)
        if best is None or value < best['value']:
            best = dict(y=y.copy(), **run)
    _, gradient = bank.objective(best['y'], target, True)
    mapping = (np.linalg.norm(gradient) if bank.geometry == 'sphere'
               else np.linalg.norm(best['y']-project(best['y']-gradient, bank, bounds)))
    best.update(total_iterations=sum(run['iterations'] for run in runs),
                starts_run=len(runs), random_starts=n_starts, runs=runs,
                gradient_mapping=float(mapping),
                features=bank.features(best['y'][None, :])[0])
    return best


def _fit_tree_block(model, indices, features):
    model.counters = dict.fromkeys(model.counters, 0)
    model._build_trees(indices, features)
    return model.trees, model.inbags, model.bank_trace, model.candidate_trace, model.counters


def _aggregate_block(items, bank, bounds, iterations, starts, seed, solver_scale=None):
    result = {}
    for key, points in items:
        target = bank.features(points).mean(0)
        start = frechet_mean(points, bank.geometry)[None, :]
        key_seed = int(hashlib.sha256(repr((seed,key)).encode()).hexdigest()[:8], 16)
        result[key] = solve(target, bank, starts=start, bounds=bounds,
                            max_iter=iterations, n_starts=starts, seed=key_seed, solver_scale=solver_scale)
    return result


class Forest:
    """forest: global cached bank; tree: in-bag root bank; node_global: redraw
    pairs from the global sample; node_local: new references from node subjects.
    Prediction always uses a separate global bank for sigmoid leaf/outer solves.
    """
    def __init__(self,ntrees=12,max_depth=4,min_leaf=12,mtry=5,ref_size=48,Q=128,split_h=.2,pred_h=.2,
                 geometry='euclidean',reference_policy='forest',seed=1,sample_fraction=.8,sampling='subsample',
                 complete=False,min_gain=1e-12,leaf_rule='sigmoid',solver_iter=150,
                 n_starts=3,bounds=None,n_jobs=1,solver_scale=None):
        self.ntrees=_integer(ntrees,'ntrees');self.max_depth=_integer(max_depth,'max_depth',0)
        self.min_leaf=_integer(min_leaf,'min_leaf');self.mtry=_integer(mtry,'mtry')
        self.ref_size=_integer(ref_size,'ref_size');self.Q=_integer(Q,'Q')
        self.split_h=split_h;self.pred_h=pred_h;self.geometry=geometry
        self.reference_policy=reference_policy;self.seed=_integer(seed,'seed',0);self.sample_fraction=sample_fraction
        self.sampling=sampling;self.complete=complete;self.min_gain=min_gain;self.leaf_rule=leaf_rule
        self.solver_iter=_integer(solver_iter,'solver_iter')
        self.solver_scale=solver_scale
        self.n_starts=_integer(n_starts,'n_starts',0);self.user_bounds=bounds
        self.n_jobs=_integer(n_jobs,'n_jobs')
        if reference_policy not in ('forest','tree','node_global','node_local'):raise ValueError('Invalid reference policy.')
        if sampling not in ('subsample','bootstrap') or not 0<sample_fraction<=1:raise ValueError('Invalid sampling.')
        if min(ntrees,min_leaf,mtry,ref_size,Q)<1 or max_depth<0:raise ValueError('Invalid tree controls.')
        if leaf_rule not in ('frechet','sigmoid'):raise ValueError('Invalid leaf rule.')

    def _bank(self,ids,stream):
        self.counters['split_bank_builds']+=1
        b=Bank.make(self.y[ids],self.split_h,self.geometry,self.Q,int(rng_for(self.seed,stream).integers(2**31-1)),self.complete)
        self.counters['reference_distance_evaluations']+=b.Q
        return b

    def _features(self,bank,ids):
        f=bank.features(self.y[ids]); c=self.counters
        c['response_distance_evaluations']+=len(ids)*len(bank.centers);c['feature_values']+=f.size
        c['max_single_feature_bytes']=max(c['max_single_feature_bytes'],f.nbytes)
        return f

    def fit(self,X,y):
        """Fit recursive trees and continuous leaf predictions on shared data."""
        tic=time.perf_counter();self.X=np.asarray(X,dtype=float);self.y=np.asarray(y,dtype=float)
        if self.y.ndim==1:self.y=self.y[:,None]
        if self.X.ndim!=2 or self.y.ndim!=2 or len(self.X)!=len(self.y) or not len(self.y) or not np.isfinite(self.X).all() or not np.isfinite(self.y).all():raise ValueError('Invalid X/Y.')
        if self.geometry=='sphere' and not np.allclose(np.linalg.norm(self.y,axis=1),1,atol=1e-7):raise ValueError('Nonunit responses.')
        n,p=self.X.shape
        # Explicit fixed bounds define the population prediction domain. The
        # training-range fallback is a computational, data-dependent domain.
        self.bounds=_bounds(self.user_bounds,self.y.shape[1]) if self.user_bounds is not None else (self.y.min(0),self.y.max(0))
        self.counters={k:0 for k in ['split_bank_builds','reference_distance_evaluations','response_distance_evaluations','feature_values','max_single_feature_bytes','node_visits','scan_observations','candidate_thresholds','leaf_count','internal_nodes']}
        # ref_size (paper r) is clipped to the root sample only, never to a child.
        self.reference_ids=rng_for(self.seed,10).choice(n,min(n,self.ref_size),replace=False)
        self.bank=None; F=None
        if self.reference_policy=='forest':self.bank=self._bank(self.reference_ids,11);F=self._features(self.bank,np.arange(n))
        if self.leaf_rule=='sigmoid':
            self.pred_bank=Bank.make(self.y[self.reference_ids],self.pred_h,self.geometry,self.Q,self.seed+71,complete=self.complete)
            self.Fpred=self.pred_bank.features(self.y)
        self.trees=[];self.inbags=[];self.bank_trace=[];self.candidate_trace={}
        workers=min(getattr(self,'n_jobs',1), self.ntrees)
        if workers==1:
            self._build_trees(range(self.ntrees),F)
        else:
            worker=copy(self)
            worker.last_prediction_details=[]
            blocks=np.array_split(np.arange(self.ntrees),workers)
            with ProcessPoolExecutor(workers) as pool:
                futures=[pool.submit(_fit_tree_block,worker,block,F) for block in blocks]
                parts=[future.result() for future in futures]
            for trees,inbags,trace,candidates,counters in parts:
                self.trees.extend(trees)
                self.inbags.extend(inbags)
                self.bank_trace.extend(trace)
                self.candidate_trace.update(candidates)
                for key,value in counters.items():
                    if key=='max_single_feature_bytes':
                        self.counters[key]=max(self.counters[key],value)
                    else:
                        self.counters[key]+=value
        self.fit_time=time.perf_counter()-tic
        return self

    def _build_trees(self, indices, F):
        n=len(self.y)
        for tree_index in indices:
            t=int(tree_index)
            ids=rng_for(self.seed,20,t).choice(n,max(1,int(n*self.sample_fraction)),replace=self.sampling=='bootstrap')
            self.inbags.append(ids.copy());tb=self.bank;tf=F;refs=self.reference_ids
            if self.reference_policy=='tree':
                pool=np.unique(ids);refs=rng_for(self.seed,21,t).choice(pool,min(self.ref_size,len(pool)),replace=False)
                tb=self._bank(refs,1000+t);tf=self._features(tb,np.arange(n))
            self.trees.append(self._grow(ids,0,1,t,tf,tb,refs))

    def _grow(self,ids,depth,path,t,F,bank,refs):
        """Scan every admissible threshold; keep bootstrap occurrence counts."""
        n=len(ids);self.counters['node_visits']+=n;node=dict(indices=ids.copy(),depth=depth,path=path,n=n,leaf=True)
        best=None;best_gain=self.min_gain
        if depth<self.max_depth and n>=2*self.min_leaf:
            if self.reference_policy in ('node_local','node_global'):
                if self.reference_policy=='node_local':
                    pool=np.unique(ids);refs=rng_for(self.seed,31,t,path).choice(pool,min(self.ref_size,len(pool)),replace=False)
                else:refs=self.reference_ids
                bank=self._bank(refs,int(rng_for(self.seed,32,t,path).integers(2**31-1)));f=self._features(bank,ids)
            else:f=F[ids]
            self.bank_trace.append(dict(tree=t,path=path,signature=bank.signature,reference_ids=refs.tolist(),Q=bank.Q))
            coords=rng_for(self.seed,40,t,path).choice(self.X.shape[1],min(self.mtry,self.X.shape[1]),replace=False)
            self.candidate_trace[t,path]=coords.copy()
            for j in coords:
                cuts,scores=score_curve(self.X[ids,j],f,self.min_leaf)
                self.counters['scan_observations']+=n;self.counters['candidate_thresholds']+=len(cuts)
                if len(cuts):
                    k = 0
                    for i in range(1, len(scores)):
                        if _better_gain(scores[i], scores[k]):
                            k = i
                    if scores[k] > self.min_gain and (best is None or _better_gain(scores[k], best_gain)):
                        best_gain = float(scores[k])
                        best = (int(j), float(cuts[k]))
        if best is None:
            self.counters['leaf_count']+=1;detail=None
            if self.leaf_rule=='frechet':pred=frechet_mean(self.y[ids],self.geometry)
            else:
                target=self.Fpred[ids].mean(0);start=frechet_mean(self.y[ids],self.geometry)[None,:]
                # Exact centroid counts bootstrap occurrences; random starts do not
                # restrict the range of the continuous predicted response.
                detail=solve(target,self.pred_bank,starts=start,bounds=self.bounds,
                             max_iter=self.solver_iter,n_starts=self.n_starts,solver_scale=self.solver_scale,
                             seed=int(rng_for(self.seed,75,t,path).integers(2**31-1)))
                pred=detail['y']
            node.update(pred=pred,detail=detail);return node
        self.counters['internal_nodes']+=1;j,cut=best;l=self.X[ids,j]<cut
        node.update(leaf=False,feature=j,cut=cut,gain=best_gain)
        node['left']=self._grow(ids[l],depth+1,path*2,t,F,bank,refs)
        node['right']=self._grow(ids[~l],depth+1,path*2+1,t,F,bank,refs)
        return node

    def leaf_nodes(self):
        """Return terminal nodes, with predictions and solver diagnostics."""
        def visit(n):return [n] if n['leaf'] else visit(n['left'])+visit(n['right'])
        return [visit(t) for t in self.trees]

    def route(self,X):
        """Apply the saved strict-left threshold convention to query rows."""
        X=np.asarray(X,dtype=float)
        if not hasattr(self,'trees'):raise ValueError('Fit the forest before prediction.')
        if X.ndim!=2 or X.shape[1]!=self.X.shape[1] or not np.isfinite(X).all():raise ValueError('Invalid query predictors.')
        out=[]
        for tree in self.trees:
            ans=[None]*len(X)
            def visit(node,rows):
                if not len(rows):return
                if node['leaf']:
                    for i in rows:ans[i]=node
                else:
                    l=X[rows,node['feature']]<node['cut'];visit(node['left'],rows[l]);visit(node['right'],rows[~l])
            visit(tree,np.arange(len(X)));out.append(ans)
        return out

    def predict(self,X,*,n_jobs=None):
        """Aggregate the predicted objects, not the original leaf centroids."""
        workers=getattr(self,'n_jobs',1) if n_jobs is None else _integer(n_jobs,'n_jobs')
        tic=time.perf_counter();nodes=self.route(X)
        self.last_prediction_details=[]
        if len(X)==0:return np.empty((0,self.y.shape[1]))
        a=np.array([[nodes[t][i]['pred'] for t in range(self.ntrees)] for i in range(len(X))])
        if self.leaf_rule=='frechet':result=frechet_batch(a,self.geometry)
        elif self.ntrees==1:
            result = a[:, 0]
            cache = {}
            for node in nodes[0]:
                key = node['path']
                if key not in cache:
                    cache[key] = dict(y=node['pred'], features=node['detail']['features'],
                                      value=0., initial_value=0., trace=[0.], status='single_tree',
                                      iterations=0, total_iterations=0, starts_run=0,
                                      random_starts=0, runs=[], gradient_mapping=0.)
                self.last_prediction_details.append(cache[key])
        else:
            keys=[]
            first={}
            for i in range(len(X)):
                key=tuple(nodes[t][i]['path'] for t in range(self.ntrees))
                first.setdefault(key,i)
                keys.append(key)
            items=[(key,a[i]) for key,i in first.items()]
            args=(self.pred_bank,self.bounds,self.solver_iter,self.n_starts,self.seed,getattr(self,'solver_scale',None))
            workers=min(workers,len(items))
            if workers==1:
                cache=_aggregate_block(items,*args)
            else:
                with ProcessPoolExecutor(workers) as pool:
                    futures=[pool.submit(_aggregate_block,items[i::workers],*args) for i in range(workers)]
                    cache={}
                    for future in futures:
                        cache.update(future.result())
            self.last_prediction_details=[cache[key] for key in keys]
            result=np.array([detail['y'] for detail in self.last_prediction_details])
        self.predict_time=time.perf_counter()-tic;return result


def evaluate(y,pred,bank):
    """Return squared-distance error and a common fixed-bank feature loss."""
    return dict(distance=float(np.mean(point_distances(y,pred,bank.geometry)**2)),
                common_loss=float(np.mean((bank.features(y)-bank.features(pred))**2)/2))
