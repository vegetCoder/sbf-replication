"""Paired prediction, approximation and reference-reuse studies (Sections 4.2 and 4.4)."""

import ctypes
import hashlib
import json

from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.special import expit

from local_frechet import _fit, _means, _weights
from sbf import distances, frechet_mean, frechet_batch, rng_for, point_distances, score_curve, _better_gain

HERE = Path(__file__).resolve().parent
SCAN = ctypes.CDLL(str(HERE/'prefix.so')).scan
DBL = np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
INT = np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
SCAN.argtypes = [DBL,ctypes.c_int,INT,DBL,ctypes.c_int,ctypes.c_int,DBL]
SCAN.restype = ctypes.c_int

def atomic(path, obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False))
    tmp.replace(path)

def inputs(e,r):
    file=HERE/f'inputs/e{e}_r{r:03d}.bin'
    width=(2,6,3)[e-1]
    with file.open('rb') as stream:
        def read(n,p):
            return np.fromfile(stream,'<f8',n*p).reshape(n,p,order='F')
        x,y,xt,yt=read(240,20),read(240,width),read(600,20),read(600,width)
        assert not stream.read(1)
    assert all(np.isfinite(v).all() for v in (x,y,xt,yt))
    return x,y,xt,yt,hashlib.sha256(file.read_bytes()).hexdigest()

def pairs(e,r,stream,q):
    return np.random.default_rng(np.random.SeedSequence([20261206,e,r,stream])).integers(0,240,(q,2))

def features(d,pair,h,shift,dq=None):
    a,b=pair.T
    radius=d[a,b]
    query=(d if dq is None else dq)[:,a]
    return np.ascontiguousarray((query<=radius+shift).astype(float) if h is None else expit((radius-query)/h))

def best(x,f,ids,cols,minimum=12,check=False):
    gain=1e-12; winner=None
    for col in cols:
        idx=np.ascontiguousarray(ids[np.argsort(x[ids,col],kind='stable')],dtype=np.int32)
        vals=np.ascontiguousarray(x[idx,col])
        scores=np.zeros(len(ids))
        k=SCAN(f,f.shape[1],idx,vals,len(ids),minimum,scores)
        if check:
            cuts, oracle=score_curve(x[ids,col],f[ids],minimum)
            ok=np.arange(minimum,len(idx)-minimum+1)
            ok=ok[vals[ok-1]<vals[ok]]
            np.testing.assert_allclose(scores[ok],oracle,rtol=2e-13,atol=2e-15)
        if k>0 and scores[k]>1e-12 and (winner is None or _better_gain(scores[k],gain)):
            cut=vals[k-1]/2+vals[k]/2
            winner=(int(col),float(cut if cut>vals[k-1] else vals[k]))
            gain=scores[k]
    return winner

def fit_forest(x,y,xt,geom,d,mainpairs,h,shift,seed,policy,check,trees=100):
    wall,cpu=perf_counter(),process_time()
    common=features(d,mainpairs,h,shift) if policy=='forest' else None
    def local_features(pool,stream):
        draw=pool[stream.integers(len(pool),size=(len(mainpairs),2))]
        return features(d,draw,h,shift)
    layout=[]; roots=[]
    for t in range(trees):
        bag=rng_for(seed,20,t).choice(len(y),192,replace=False)
        tree_f=common if policy!='tree' else local_features(np.sort(bag),rng_for(seed,101,t))
        def grow(ids,depth,path):
            split=None
            if depth<4 and len(ids)>=24:
                f=tree_f
                if policy.startswith('node'):
                    pool=np.sort(ids) if policy=='node_local' else np.arange(len(y))
                    f=local_features(pool,rng_for(seed,102,t,path))
                cols=rng_for(seed,40,t,path).choice(x.shape[1],5,replace=False)
                split=best(x,f,ids,cols,check=check and t==0 and path==1)
            if path==1: roots.append(split)
            if split is None:
                return frechet_mean(y[ids],geom)
            j,cut=split
            mask=x[ids,j]<cut
            return (j,cut,grow(ids[mask],depth+1,path*2),grow(ids[~mask],depth+1,path*2+1))
        layout.append(grow(bag,0,1))
    fit_s=perf_counter()-wall;fit_cpu=process_time()-cpu
    wall,cpu=perf_counter(),process_time()
    outcomes=np.empty((len(xt),trees,y.shape[1]))
    def route(node,ix,t):
        if isinstance(node,tuple):
            j,cut,left,right=node; mask=xt[ix,j]<cut
            route(left,ix[mask],t);route(right,ix[~mask],t)
        else:outcomes[ix,t]=node
    for t,node in enumerate(layout):route(node,np.arange(len(xt)),t)
    pred=frechet_batch(outcomes,geom)
    return pred,dict(roots=roots,fit_s=fit_s,fit_cpu=fit_cpu,pred_s=perf_counter()-wall,pred_cpu=process_time()-cpu)
