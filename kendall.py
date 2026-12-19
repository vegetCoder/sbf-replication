"""Global Fréchet and Qiu-style local Fréchet regression on planar Kendall shapes.

Rows of z are centered, unit-norm complex configurations with labeled landmarks.
All Fréchet losses use the SO(2) quotient distance acos(abs(z^H y)). The
Qiu LC/LL weight formulas are from Code_RFWLFR/main.R. Its published
wrapper does not cover planar Kendall responses. Here both tree impurity and
terminal prediction minimize the corresponding squared geodesic objective.
"""
from dataclasses import dataclass

import numpy as np


def _check_shapes(z):
    z = np.asarray(z, dtype=np.complex128)
    if (z.ndim != 2 or not np.isfinite(z).all() or
            np.max(np.abs(z.mean(axis=1))) > 1e-7 or
            np.max(np.abs(np.linalg.norm(z, axis=1) - 1)) > 1e-7):
        raise ValueError("Expected centered, unit-norm complex preshapes, one shape per row")
    return np.ascontiguousarray(z)


def _inner(centers, z):
    return centers.conj() @ z.T


def _angles(inner):
    return np.arccos(np.clip(abs(inner), 0., 1.))


def _unit(z):
    z = z - z.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(z, axis=1)
    if np.any(norm < 1e-13):
        raise ArithmeticError("Degenerate initial reference direction")
    return z / norm[:, None]


def _log_average(centers, z, weights, inner, angles):
    mag = abs(inner)
    phase = np.divide(inner.conj(), mag, out=np.ones_like(inner), where=mag>1e-14)
    scales = np.divide(angles, np.sin(angles), out=np.ones_like(angles), where=angles>1e-7)
    step = ((weights*scales)*phase) @ z
    step -= np.sum(step*centers.conj(), axis=1)[:, None]*centers
    return step


def _exp(centers, tangent, steps):
    norm = np.linalg.norm(tangent, axis=1)
    length = steps*norm
    return _unit(np.cos(length)[:,None]*centers +
                 (steps*np.sinc(length/np.pi))[:,None]*tangent)


def _frechet(z, weights, anchor, aligned=None, tol=2e-8, iterations=80):
    """Solve locally from a training-anchored start. The objective is half the risk."""
    if aligned is None:
        inner = anchor.conj() @ z.T
        phase = np.divide(inner.conj(), abs(inner), out=np.ones_like(inner), where=abs(inner)>1e-14)
        aligned = phase[:, None]*z
    init = weights @ aligned
    init[np.linalg.norm(init,axis=1)<1e-10] = anchor
    centers = _unit(init)
    active = np.arange(len(centers))
    for _ in range(iterations):
        c, w = centers[active], weights[active]
        inner = _inner(c,z)
        theta = _angles(inner)
        step = _log_average(c,z,w,inner,theta)
        norms = np.linalg.norm(step,axis=1)
        move = norms > tol
        if not np.any(move):
            break
        active = active[move]
        c, w, step, norms = c[move], w[move], step[move], norms[move]
        cost = .5*np.sum(w*theta[move]**2,axis=1)
        lengths = np.ones(len(c))
        pending = np.arange(len(c))
        for _ in range(25):
            proposal = _exp(c[pending],step[pending],lengths[pending])
            next_cost = .5*np.sum(w[pending]*_angles(_inner(proposal,z))**2,axis=1)
            good = next_cost <= cost[pending] - 1e-4*lengths[pending]*norms[pending]**2 + 1e-15
            centers[active[pending[good]]] = proposal[good]
            pending = pending[~good]
            if not len(pending):
                break
            lengths[pending] *= .5
    final_in = _inner(centers,z)
    final_angle = _angles(final_in)
    residual = np.linalg.norm(_log_average(centers,z,weights,final_in,final_angle),axis=1)
    return centers, np.sum(weights*final_angle**2,axis=1), residual


def _ll_weights(raw, x, query):
    """Intercept of local linear WLS using MASS::ginv's relative tolerance."""
    out = np.empty_like(raw)
    for i, (a, target) in enumerate(zip(raw, query)):
        ids = np.flatnonzero(a)
        design = np.column_stack([np.ones(len(ids)), x[ids]-target])
        lhs = design.T @ (a[ids,None] * design)
        out[i] = 0.
        out[i,ids] = (np.linalg.pinv(lhs, rcond=np.sqrt(np.finfo(float).eps), hermitian=True)[0]
                      @ design.T)*a[ids]
    return out


def _split_value(values, rng):
    unique = np.unique(values)
    if len(unique) < 2:
        return None
    centers = np.sort(rng.choice(unique, 2, replace=False))
    for _ in range(100):
        threshold = centers.mean()
        left = values <= threshold
        if not left.any() or left.all():
            return None
        updated = np.array([values[left].mean(), values[~left].mean()])
        if np.array_equal(centers, updated):
            return threshold
        centers = updated
    return centers.mean()


@dataclass
class Node:
    members: np.ndarray
    feature: int = -1
    cut: float = 0.
    left: object = None
    right: object = None


def _split_impurity(z, ids, anchor):
    if len(ids) == 1:
        return 0., 0.
    _, risk, residual = _frechet(z[ids], np.full((1,len(ids)),1/len(ids)), anchor)
    return len(ids)*float(risk[0]), float(residual[0])


class _QiuForest:
    def __init__(self, x, z, anchor, seed, trees, depth, mtry, min_leaf, replay=None):
        self.starts = []
        self.trees = []
        self.gain_importance = np.zeros(x.shape[1])
        self.max_impurity_residual = 0.
        rng = np.random.default_rng(seed)

        def grow(ids, level):
            node = Node(ids)
            if len(ids) < 2*min_leaf or level == depth:
                return node
            best = np.inf
            partition = None
            for j in (range(x.shape[1]) if replay is not None else rng.choice(x.shape[1], mtry, replace=False)):
                cut = _split_value(x[ids,j],rng)
                if cut is None:
                    continue
                low = x[ids,j] <= cut
                a, b = ids[low], ids[~low]
                if min(len(a),len(b)) < min_leaf:
                    continue
                risk_a, grad_a = _split_impurity(z,a,anchor)
                risk_b, grad_b = _split_impurity(z,b,anchor)
                self.max_impurity_residual = max(self.max_impurity_residual,grad_a,grad_b)
                if risk_a+risk_b < best:
                    best = risk_a+risk_b
                    partition = j,cut,a,b
            if partition is not None:
                node.feature, node.cut, a, b = partition
                parent_risk, _ = _split_impurity(z,ids,anchor)
                self.gain_importance[node.feature] += (parent_risk-best)/(root_size*trees)
                node.left = grow(a,level+1)
                node.right = grow(b,level+1)
            return node

        for t in range(trees):
            if replay is None:
                ids = np.unique(rng.integers(len(x), size=len(x)))
                self.starts.append((ids, rng.bit_generator.state))
            else:
                ids, state = replay[t]
                rng.bit_generator.state = state
            root_size = len(ids)
            self.trees.append(grow(ids,0))

    def weights(self, query, n):
        weights = np.zeros((len(query), n))
        def visit(node, rows):
            if not len(rows):
                return
            if node.feature < 0:
                weights[np.ix_(rows, node.members)] += 1/len(node.members)
                return
            left = query[rows,node.feature] <= node.cut
            visit(node.left,rows[left])
            visit(node.right,rows[~left])
        for tree in self.trees:
            visit(tree,np.arange(len(query)))
        return weights/len(self.trees)


class KendallModel:
    def __init__(self, x, z, method, forest=None):
        self.x = np.asarray(x,dtype=float)
        self.z = z
        self.method = method
        self.forest = forest
        # Rotation-consistent initial representative chosen from training data only.
        self.anchor = z[0]
        cross = self.anchor.conj() @ z.T
        self.aligned = z * np.divide(cross.conj(),abs(cross),out=np.ones_like(cross),where=abs(cross)>1e-14)[:,None]
        self.xc = x - x.mean(0)
        self.covinv = np.linalg.pinv(np.atleast_2d(np.cov(x.T,ddof=1)),hermitian=True)
        self.diagnostics = dict(predictions=0,max_residual=0.,residual_over_1e_minus_6=0,
                                min_raw_weight_sum=1.,max_abs_weight_sum=1.,
                                max_impurity_residual=forest.max_impurity_residual if forest else 0.)

    def weights(self, query):
        if self.method == 'GlobalFrechet':
            return (1+(query-self.x.mean(0)) @ self.covinv @ self.xc.T) / len(self.x)
        w = self.forest.weights(query,len(self.x))
        return _ll_weights(w,self.x,query) if self.method == 'Qiu_LL' else w

    def predict(self, query):
        q = np.asarray(query,dtype=float)
        if q.ndim != 2 or q.shape[1]!=self.x.shape[1] or not np.isfinite(q).all():
            raise ValueError('Invalid predictor matrix')
        out = np.empty((len(q),self.z.shape[1]),dtype=complex)
        for start in range(0,len(q),96):
            sl = slice(start,start+96)
            w = self.weights(q[sl])
            totals = w.sum(1)
            if not np.isfinite(w).all() or np.min(totals)<1e-10:
                raise ArithmeticError('Degenerate signed Frechet weights')
            self.diagnostics['min_raw_weight_sum'] = min(self.diagnostics['min_raw_weight_sum'],float(totals.min()))
            # Positive rescaling preserves the weighted argmin in rank-deficient WLS fits.
            w /= totals[:,None]
            self.diagnostics['max_abs_weight_sum'] = max(self.diagnostics['max_abs_weight_sum'],float(np.abs(w).sum(1).max()))
            out[sl], _, residual = _frechet(self.z,w,self.anchor,self.aligned)
            self.diagnostics['predictions'] += len(residual)
            self.diagnostics['max_residual'] = max(self.diagnostics['max_residual'],float(residual.max()))
            self.diagnostics['residual_over_1e_minus_6'] += int(np.sum(residual>1e-6))
        return out


def _training(x,z):
    x = np.ascontiguousarray(x,dtype=float)
    z = _check_shapes(z)
    if x.ndim!=2 or len(x)!=len(z) or len(x)<2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError('Invalid training data')
    return x,z


def fit_qiu_pair(X_train,Z_train,seed=0,ntrees=12,depth=3,mtry=None,min_leaf=1):
    """Share the response-adapted Fréchet forest for LC and LL prediction."""
    x,z = _training(X_train,Z_train)
    if mtry is None:
        mtry = max(1, int(np.sqrt(x.shape[1])))
    if not 1<=mtry<=x.shape[1] or ntrees<1 or min_leaf<1 or depth<0:
        raise ValueError('Invalid forest configuration')
    forest = _QiuForest(x,z,z[0],seed,ntrees,depth,mtry,min_leaf)
    return {name:KendallModel(x,z,name,forest) for name in ('Qiu_LC','Qiu_LL')}


def fit_external(X_train,Z_train,method,seed=0,ntrees=12,depth=3,mtry=None,min_leaf=1):
    if method == 'GlobalFrechet':
        x,z = _training(X_train,Z_train)
        return KendallModel(x,z,method)
    if method in ('Qiu_LC','Qiu_LL'):
        return fit_qiu_pair(X_train,Z_train,seed,ntrees,depth,mtry,min_leaf)[method]
    raise ValueError('Unknown method: '+str(method))
