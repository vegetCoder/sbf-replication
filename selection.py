import ctypes
from pathlib import Path
import numpy as np
from local_frechet import _means, _risk
from sbf import point_distances, _better_gain

HERE = Path(__file__).resolve().parent

def median_ball_offset(distance):
    n = len(distance)
    return float(np.median(distance[np.tril_indices(n,-1)])) if n>1 else 0.


def best_cut(curves):
    best = (0.,None,None)
    for j,cuts,gains in curves:
        if len(cuts):
            k = 0
            for i in range(1,len(gains)):
                if gains[i]>gains[k] and _better_gain(gains[i],gains[k]):
                    k = i
            if gains[k]>best[0] and (best[1] is None or _better_gain(gains[k],best[0])):
                best = float(gains[k]), j, float(cuts[k])
    return best


class GlobalWeights:
    def __init__(self,x):
        self.center = x.mean(0)
        design = x-self.center
        self.operator = np.linalg.pinv(design)
        self.n = len(x)

    def __call__(self,query):
        return 1/self.n + (query-self.center)@self.operator


def sphere_objective(y,w,z):
    return .5*np.sum(w*np.arccos(np.clip(z@y.T,-1.,1.))**2,axis=1)


def sphere_fit(y,w,max_iterations=125):
    """Minimize the signed geodesic objective by Armijo Riemannian descent."""
    z = w@y
    z /= np.linalg.norm(z,axis=1,keepdims=True)
    for _ in range(max_iterations):
        cosine = np.clip(z@y.T,-1.,1.)
        theta = np.arccos(cosine)
        factor = np.divide(theta,np.sin(theta),out=np.ones_like(theta),where=theta>1e-8)
        tangent = (w*factor)@y
        tangent -= np.sum(z*tangent,axis=1,keepdims=True)*z
        norm = np.linalg.norm(tangent,axis=1)
        active = np.flatnonzero(norm>2.e-8)
        if not len(active):
            return z,float(norm.max())
        step = np.ones(len(z))
        old = .5*np.sum(w*theta**2,axis=1)
        for _ in range(35):
            move = step[active]*norm[active]
            candidate = (np.cos(move)[:,None]*z[active] +
                         (np.sinc(move/np.pi)*step[active])[:,None]*tangent[active])
            candidate /= np.linalg.norm(candidate,axis=1,keepdims=True)
            obj = sphere_objective(y,w[active],candidate)
            ok = obj <= old[active]-1e-4*step[active]*norm[active]**2+2e-15
            z[active[ok]] = candidate[ok]
            active = active[~ok]
            if not len(active):
                break
            step[active] *= .5
        if len(active):
            raise ArithmeticError('Sphere Armijo line search stalled')
    raise ArithmeticError('Signed spherical regression residual exceeded tolerance')


def predict_weighted(y,w,geometry,bounds,*,sphere_iterations=125):
    if not np.isfinite(w).all() or not np.allclose(w.sum(1),1.,atol=1e-6):
        raise ArithmeticError('Invalid regression weights')
    if geometry=='euclidean':
        return np.clip(w@y,*bounds),0.
    batch = [sphere_fit(y,w[i:i+250],sphere_iterations) for i in range(0,len(w),250)]
    return np.vstack([z for z,_ in batch]), max(r for _,r in batch)

def kernel_cut(x,ids,coords,kernel,minimum):
    n=len(ids)
    base=kernel[np.ix_(ids,ids)].sum()/n
    curves=[]
    for j in coords:
        ordered=ids[np.argsort(x[ids,j],kind='stable')]
        values=x[ordered,j]
        k=np.arange(minimum,n-minimum+1)
        k=k[values[k-1]<values[k]]
        tri=np.tril(kernel[np.ix_(ordered,ordered)],-1)
        left=2*np.cumsum(tri.sum(1))[k-1]
        right=2*np.cumsum(tri.sum(0)[::-1])[::-1][k]
        cuts=.5*values[k-1]+.5*values[k]
        curves.append((j,np.where(cuts<=values[k-1],values[k],cuts),(base-left/k-right/(n-k))/n))
    return best_cut(curves)


def load(folder, example, p, n=200):
    width = (2, 6, 3)[example-1]
    with (folder/'data.bin').open('rb') as f:
        def matrix(n, k):
            return np.fromfile(f, '<f8', n*k).reshape(n, k, order='F')
        x, raw = matrix(n, p), matrix(n, width)

        bags = np.fromfile(f, '<i4', n*100).reshape(100, n)-1
        assert not f.read(1) and bags.min() >= 0 and bags.max() < n
    assert np.isfinite(raw).all()
    if example == 1:
        assert raw[:, 1].min() >= 0
    if example == 3:
        np.testing.assert_allclose(np.linalg.norm(raw, axis=1), 1., atol=1e-14)
    return x, raw, bags


def frechet_scores(x, y, bags, geometry, reductions=None, partitions=None):
    # The current FRF proposes the optimal 1-D two-means cut on each candidate
    # coordinate. Evaluate those cuts together, using identical controls to SI/BI.
    importance = np.zeros(x.shape[1])

    def grow(ids, depth, parent, path=1):
        nonlocal tree_decrease
        n = len(ids)
        if n < 10 or depth == 19:
            return
        values = x[ids]
        ordered = np.sort(values, axis=0)
        ranks = np.arange(1, n)[:, None]
        prefix = np.cumsum(ordered-ordered.mean(0), axis=0)
        separation = prefix[:-1]**2/ranks + (prefix[-1]-prefix[:-1])**2/(n-ranks)
        separation[ordered[:-1] == ordered[1:]] = -np.inf
        best = np.argmax(separation, axis=0)
        prefix_x = np.cumsum(ordered, axis=0)
        sums = prefix_x[best, np.arange(x.shape[1])]
        cuts = .5*(sums/(best+1)+(prefix_x[-1]-sums)/(n-best-1))
        left = (values <= cuts).T
        sizes = left.sum(1)
        features = np.flatnonzero((sizes >= 5) & (n-sizes >= 5))
        if not len(features):
            return
        masks = np.concatenate((left[features], ~left[features]))
        weights = masks/masks.sum(1, keepdims=True)
        response = y[ids]
        means = _means(response, weights, geometry)
        if geometry == 'sphere':
            squared = np.arccos(np.clip(means @ response.T, -1, 1))**2
            losses = (masks*squared).sum(1)
        else:
            residual = response[None, :, :]-means[:, None, :]
            losses = np.einsum('ij,ijk,ijk->i', masks, residual, residual)
        a, b = np.split(losses, 2)
        k = np.argmin(a+b)
        gain = parent-(a[k]+b[k])
        if gain > 0:
            j = features[k]
            importance[j] += gain/len(bag)/len(bags)
            if reductions is not None:
                tree_decrease += gain
            if partitions is not None:
                splits[path] = (j, cuts[j])
            grow(ids[left[j]], depth+1, a[k], 2*path)
            grow(ids[~left[j]], depth+1, b[k], 2*path+1)

    for bag in bags:
        ids = np.sort(bag)
        root_loss = _risk(y[ids], geometry)
        tree_decrease = 0.
        splits = {}
        grow(ids, 0, root_loss)
        if partitions is not None:
            partitions.append(splits)
        if reductions is not None:
            reductions.append(tree_decrease/root_loss)
    return importance


def forest(x,k,bags,method):
    n,p=x.shape
    trees=len(bags)
    imp,ratios,cuts=np.zeros(p),np.zeros(trees),np.zeros(trees)
    features=np.zeros(trees,dtype=np.int32)
    fun=ctypes.CDLL(str(HERE/"forest.so")).forest
    I,D=ctypes.POINTER(ctypes.c_int),ctypes.POINTER(ctypes.c_double)
    callback=ctypes.CFUNCTYPE(None,I,I,ctypes.c_int,I,ctypes.c_int,I,D,D)
    @callback
    def tie_scan(indices,counts,u,coords,length,feature,cut,best):
        ids=np.ctypeslib.as_array(indices,(u,))
        counts=np.ctypeslib.as_array(counts,(n,))
        selected=np.ctypeslib.as_array(coords,(length,))
        gain,j,threshold=kernel_cut(x,np.repeat(ids,counts[ids]),selected,k,5)
        feature[0]=-1 if j is None else int(j)
        cut[0]=0 if j is None else threshold
        best[0]=gain
    doubles=np.ctypeslib.ndpointer(dtype="float64",flags="C_CONTIGUOUS")
    integers=np.ctypeslib.ndpointer(dtype="int32",flags="C_CONTIGUOUS")
    fun.argtypes=[doubles,doubles,integers,ctypes.c_int,ctypes.c_int,ctypes.c_int,
                  doubles,doubles,integers,doubles,callback]
    fun.restype=None
    fun(x,k,bags,n,p,trees,imp,ratios,features,cuts,tie_scan)
    assert np.isfinite(imp).all() and imp.min()>=0 and ratios.min()>=0 and ratios.max()<1+1e-10
    assert min(features)>=0 and max(features)<p
    if method=="SBF":
        imp *= 2  # historical sigmoid importance uses squared, not half-squared disagreement
    return dict(importance=imp.tolist(),train=ratios.mean(),
                root_feature=features.tolist(),root_cut=cuts.tolist())


def gfr(x,y,e,p,r):
    geom="sphere" if e==3 else "euclidean"
    bounds=([-np.inf,0.] if e==1 else -np.inf,np.inf)
    model=GlobalWeights(x)
    def loss(query,truth):
        fitted,_=predict_weighted(y,model(query),geom,bounds,sphere_iterations=2000)
        return (point_distances(truth,fitted,geom)**2).reshape(-1,len(y)).mean(1)
    base=loss(x,y).item()
    seed=np.random.SeedSequence([20261206,415,200,e,p,r])
    increases=[]
    for j,stream in enumerate(seed.spawn(p)):
        rng=np.random.default_rng(stream)
        query=np.tile(x,(5,1))
        query[:,j]=np.concatenate([rng.permutation(x[:,j]) for _ in range(5)])
        increases.append((loss(query,np.tile(y,(5,1)))-base).tolist())
    return dict(importance=np.mean(increases,axis=1).tolist(),baseline=base,permutations=increases,
                refit_r2=1-base*len(y)/_risk(y,geom))
