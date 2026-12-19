"""Matched-data bandwidth fits for sections 4.1–4.4."""
import argparse

import json

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

import prediction as pr
import selection
ROOT = Path(__file__).resolve().parent / "results"
from sbf import Bank, Forest, solve, rng_for

PRIMARY_H = .1
WIDTHS = (PRIMARY_H, .2, .3, .4, .5)


def selection_rows(e, p, r):
    x,y,bags = selection.load(ROOT.parent/"inputs"/f"e{e}"/f"p{p}_r{r:03d}",e,p)
    x = np.ascontiguousarray(x)
    bags = np.ascontiguousarray(bags,dtype=np.int32)
    pairs = np.random.default_rng([20261206,414,200,e,p,r]).integers(200,size=(1024,2))
    geom = "sphere" if e==3 else "euclidean"
    d = pr.distances(y,y,geom)
    np.fill_diagonal(d,0.)
    out = []
    def record(method, fit, h=None, q=None):
        hits = rankdata(-np.asarray(fit["importance"]))[:4] <= 5
        out.append(dict(e=e,p=p,rep=r,method=method,h=h,Q=q,
                        **dict(zip(("X1","X2","X3","X4"),hits.astype(int).tolist())),
                        All=int(hits.all()),train=fit["train"]))
    for q,h in [(256,h) for h in WIDTHS]+[(256,None)]:
        f = pr.features(d,pairs[:q],h,selection.median_ball_offset(d) if h is None else 0)
        gram = f @ f.T / q
        k = (gram.diagonal()[:,None]+gram.diagonal()[None,:])/2-gram
        np.fill_diagonal(k,0.)
        method = "BF" if h is None else "SBF"
        record(method, selection.forest(x,k,bags,method),h,q)
    reductions = []
    imp = selection.frechet_scores(x,y,bags,geom,reductions)
    record("RFWLCFR",dict(importance=imp,train=np.mean(reductions)))
    gf = selection.gfr(x,y,e,p,r)
    record("GFR",dict(importance=gf["importance"],train=gf["refit_r2"]))
    return out


def prediction_rows(e, r, full=False):
    x, y, xt, yt, digest = pr.inputs(e, r)
    geom = "sphere" if e == 3 else "euclidean"
    d = pr.distances(y, y, geom)
    np.fill_diagonal(d, 0.)
    seed = 20261028 + 100000*(e-1) + r-1 + 777
    ev = pr.pairs(e, r, 2, 512)
    query_truth = pr.distances(yt,y,geom)
    truth = {h:pr.features(d,ev,h,0,query_truth) for h in (PRIMARY_H,)}
    def score(pred):
        query = pr.distances(pred,y,geom)
        def loss(h):
            return np.mean((truth[h]-pr.features(d,ev,h,0,query))**2)/2
        return dict(distance=np.mean(pr.point_distances(yt,pred,geom)**2),
                    common_loss=loss(PRIMARY_H),eval_h=PRIMARY_H)
    settings = [(256,h,"forest") for h in WIDTHS] + [(q,.1,"forest") for q in (64,1024)]
    settings += [(256,.1,k) for k in ("tree","node_global","node_local")]
    if full:
        settings = [(57600,.1,"forest")]
    rows = []
    for q, h, policy in settings:
        pairs = np.indices((240,240)).reshape(2,-1).T if full else pr.pairs(e,r,1,q)
        pred, fit = pr.fit_forest(x,y,xt,geom,d,pairs,h,0,seed,policy,r==1 and not full)
        rows.append(dict(e=e,rep=r,Q=q,h=h,policy=policy,method="SBF",input_hash=digest,
                         root=list(fit["roots"][0]),fit_s=fit["fit_s"],pred_s=fit["pred_s"],**score(pred)))
    if not full:
        # The full-bank first-tree root provides a common reference for each Q.
        gram = np.zeros((240,240))
        for a in range(0,240,8):
            pair = np.column_stack((np.repeat(np.arange(a,a+8),240),np.tile(np.arange(240),8)))
            f = pr.features(d,pair,.1,0)
            gram += f@f.T
        gram /= 240**2
        ids = rng_for(seed,20,0).choice(240,192,replace=False)
        cols = rng_for(seed,40,0,1).choice(20,5,replace=False)
        top, winner = 1e-12, None
        for j in cols:
            ix = ids[np.argsort(x[ids,j],kind="stable")]
            for k in range(12,len(ix)-12+1):
                left,right = x[ix[k-1],j],x[ix[k],j]
                if left==right:
                    continue
                w = np.zeros(240)
                w[ix[:k]],w[ix[k:]] = 1/k,-1/(len(ix)-k)
                gain = (k/len(ix))*(1-k/len(ix))*(w@gram@w)
                if pr._better_gain(gain,top):
                    top,winner = gain,[int(j),float(left/2+right/2)]
        for row in rows:
            if row["h"]==.1:
                row["full_root"] = winner
                row["root_match"] = int(list(row["root"])==winner)
        shift = np.median(d[np.tril_indices(len(y),-1)])
        pred,_ = pr.fit_forest(x,y,xt,geom,d,pr.pairs(e,r,1,256),None,shift,seed,"forest",r==1)
        rows.append(dict(e=e,rep=r,Q=256,h=None,policy="forest",method="BF",input_hash=digest,**score(pred)))
        rng = rng_for(seed,83)
        trees = []
        while len(trees)<100:
            trees.extend(pr._fit(x,y,geom,rng))
        pred = pr._means(y,pr._weights(trees[:100],xt,len(y)),geom)
        rows.append(dict(e=e,rep=r,Q=None,h=None,policy="forest",method="RFWLCFR",input_hash=digest,**score(pred)))
    return rows


class PartitionForest(Forest):
    def _bank(self, ids, stream):
        self.reference_ids = np.arange(len(self.y))
        return self.fixed_bank


def leaf_rows(e, r, h):
    x, y, xt, yt, digest = pr.inputs(e,r)
    geom = "sphere" if e==3 else "euclidean"
    seed = 20261028+100000*(e-1)+r-1+777
    pair = pr.pairs(e,r,1,256)
    soft = Bank.make(y,h,geom,pairs=pair)
    hard = Bank.make(y,None,geom,pairs=pair)
    d = pr.distances(y,y,geom)
    hard.radii += np.median(d[np.tril_indices(len(y),-1)])
    if e==3:
        hard.radii = np.minimum(np.pi,hard.radii)
    eval_pairs = pr.pairs(e,r,2,512)
    evaluation = Bank.make(y,PRIMARY_H,geom,pairs=eval_pairs)
    truth = evaluation.features(yt)
    f = soft.features(y)
    out = []
    for partition,bank in (("BF",hard),("SBF",soft)):
        model = PartitionForest(ntrees=1,max_depth=3,min_leaf=16,mtry=5,ref_size=len(y),Q=256,
                                split_h=bank.h,pred_h=h,geometry=geom,seed=seed,leaf_rule="frechet")
        model.fixed_bank = bank
        model.fit(x,y)
        route = np.array([n["path"] for n in model.route(xt)[0]])
        preds = {m:np.empty_like(yt) for m in ("Frechet","SBF_gradient")}
        counts = {}
        for node in model.leaf_nodes()[0]:
            path = node["path"]
            target = f[node["indices"]].mean(axis=0)
            start = node["pred"]
            fit = solve(target,soft,starts=start[None,:],bounds=model.bounds,max_iter=150,n_starts=3,
                        seed=int(rng_for(seed,75,0,path).integers(2**31-1)))
            assert fit["starts_run"] == 4 and fit["value"] <= soft.objective(start,target)+1e-12
            counts[fit["status"]] = counts.get(fit["status"],0)+1
            preds["Frechet"][route==path] = start
            preds["SBF_gradient"][route==path] = fit["y"]
        for method,pred in preds.items():
            out.append(dict(e=e,rep=r,h=h,Q=256,partition=partition,method=method,input_hash=digest,
                            stops=counts if method=="SBF_gradient" else {},
                            distance=np.mean(pr.point_distances(yt,pred,geom)**2),
                            eval_h=PRIMARY_H,
                            common_loss=np.mean((truth-evaluation.features(pred))**2)/2))
    return out


def run(job):
    group, *args = job
    path = ROOT/group/("_".join(map(str,args))+".json")
    if path.exists():
        if group!="selection" and not all(row.get("eval_h")==PRIMARY_H for row in json.loads(path.read_text())):
            raise ValueError(f"Stale evaluation checkpoint: {path}. Use a separate output directory.")
    else:
        fn = {"selection":selection_rows,"prediction":prediction_rows,"leaves":leaf_rows,"complete":prediction_rows}[group]
        rows = fn(*args,full=True) if group=="complete" else fn(*args)
        pr.atomic(path,rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group",choices=["selection","prediction","leaves","complete"])
    parser.add_argument("workers",type=int)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    reps = 1 if args.pilot else (3 if args.group=="complete" else 100)
    jobs = []
    for r in range(1,reps+1):
        for e in (1,2,3):
            suffixes = [(p,r) for p in (20,50)] if args.group=="selection" else [(r,)]
            if args.group=="leaves":
                suffixes = [(r,PRIMARY_H)]
            jobs.extend((args.group,e,*suffix) for suffix in suffixes)
    (ROOT/args.group).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for i,_ in enumerate(pool.map(run,jobs),1):
            if i==1 or i%30==0 or i==len(jobs):
                print(args.group,i,len(jobs),flush=True)
