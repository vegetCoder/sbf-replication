"""Clinical predictor importance and permutation refits on supplied ADNI landmarks."""
import argparse
import csv
import ctypes
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import pandas as pd
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from kendall import _QiuForest, _training, fit_external
from draw_tree import draw

AGG = Path("results/adni")
N = 1516
GROUPS = ["Age","Sex","Education","MaritalStatus","Diagnosis"]
DX = {"CN":"CU", "SMC":"CU", "EMCI":"MCI", "LMCI":"MCI", "AD":"AD"}


def prepare(data_root):
    base = data_root / "outputs"
    clinical = pd.read_csv(base / "clinical_labels.csv", usecols=[
        "subject_id", "AGE", "PTGENDER", "PTEDUCAT", "PTMARRY", "DX_bl"]).set_index("subject_id")
    subject = pd.read_csv(base / "subjects.csv",usecols=["subject_id","phase"]).set_index("subject_id")
    assert clinical.index.is_unique and subject.index.is_unique
    contour = pd.read_csv(base / "LData_raw_long.csv")
    axis = [contour.pivot(index="subject_id",columns="landmark",values=c).reindex(clinical.index) for c in ["x","y"]]
    assert set(contour.subject_id)==set(clinical.index)==set(subject.index)
    assert list(axis[0].columns)==list(range(1,51))
    z = axis[0].to_numpy()+1j*axis[1].to_numpy()
    z -= z.mean(1)[:,None]
    z /= np.linalg.norm(z,axis=1)[:,None]
    dx = clinical.DX_bl.map(DX)
    assert dx.notna().all() and np.isfinite(z).all() and clinical.notna().all().all()
    design = {"Age":clinical[["AGE"]].to_numpy(), "Sex":clinical[["PTGENDER"]].eq("Female").to_numpy(),
              "Education":clinical[["PTEDUCAT"]].to_numpy(),
              "MaritalStatus":np.column_stack([clinical.PTMARRY==c for c in ["Divorced","Widowed","Never married"]]),
              "Diagnosis":np.column_stack([dx==c for c in ["MCI","AD"]])}
    assert set(clinical.PTGENDER)=={"Female","Male"}
    assert set(clinical.PTMARRY)=={"Married","Divorced","Widowed","Never married"}
    groups = {}; offset = 0
    for name, values in design.items():
        groups[name] = np.arange(offset,offset+values.shape[1]); offset += values.shape[1]
    x = np.column_stack(list(design.values())).astype(float)
    phase = subject.loc[clinical.index,"phase"].to_numpy()
    return x,z,groups,phase,dx.to_numpy(),clinical.DX_bl.to_numpy()


def align_to(z, ref):
    product = z @ ref.conj()
    return z * np.exp(-1j*np.angle(product))[:,None]


def intrinsic_mean(z):
    mean = z[0].copy()
    for _ in range(100):
        aligned = align_to(z,mean)
        cosines = np.clip(np.real(aligned @ mean.conj()),0,1)
        angles = np.arccos(cosines)
        weights = np.divide(angles,np.sin(angles),out=np.ones_like(angles),where=angles>1e-8)
        step = np.mean(weights[:,None]*(aligned-cosines[:,None]*mean),axis=0)
        length = np.linalg.norm(step)
        if length < 1e-10:
            return mean
        mean = np.cos(length)*mean + np.sinc(length/np.pi)*step
        mean /= np.linalg.norm(mean)
    raise ArithmeticError("training intrinsic mean did not converge")


def single_design(x):
    marital, dx = x[:,3:6], x[:,6:8]
    assert np.isin(x[:,[1,3,4,5,6,7]],[0,1]).all()
    assert (marital.sum(1)<=1).all() and (dx.sum(1)<=1).all()
    m = 3 - marital @ [2,3,1]
    d = dx @ [1,2]
    np.testing.assert_array_equal(marital,np.column_stack([m==k for k in (1,0,2)]))
    np.testing.assert_array_equal(dx,np.column_stack([d==1,d==2]))
    assert set(m)=={0,1,2,3} and set(d)=={0,1,2}
    return np.column_stack([x[:,:3],m,d])


def d2(z,p):
    return np.arccos(np.clip(np.abs(np.sum(z.conj()*p,axis=1)),0,1))**2


def kendall_distances(shapes):
    """Kendall angles of unit preshapes, including ties before ball ranking."""
    z = shapes / np.linalg.norm(shapes, axis=1, keepdims=True)
    cosine = np.clip(abs(z.conj() @ z.T), 0., 1.)
    distance = np.arccos(cosine)
    np.fill_diagonal(distance, 0.)
    # acos loses precision near one. Resolve those angles from aligned chords;
    # reuse the entire distance row for roundoff-identical representatives.
    eps = np.finfo(float).eps
    representative = np.arange(len(z))
    for i in range(len(z)):
        j = np.flatnonzero(cosine[i, :i] >= 1 - 64*eps)
        if not len(j):
            continue
        product = z[j] @ z[i].conj()
        aligned = z[j] * (product.conj()/abs(product))[:, None]
        chord = np.linalg.norm(z[i] - aligned, axis=1)
        angle = 2*np.arctan2(chord, np.linalg.norm(z[i] + aligned, axis=1))
        distance[i, j] = distance[j, i] = angle
        equivalent = j[chord <= 8*eps]
        if len(equivalent):
            representative[i] = representative[equivalent[0]]
    return distance[np.ix_(representative, representative)]


def table(name, records):
    rows = list(records)
    with (AGG/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def setup(data):
    global X, Z, D, BAGS, ORDERS, native, banks
    AGG.mkdir(parents=True, exist_ok=True)
    original,raw,*_ = prepare(data)
    order = np.random.default_rng(910303).permutation(N)
    X = np.ascontiguousarray(single_design(original[order]))
    raw = raw[order]
    Z = align_to(raw, intrinsic_mean(raw))
    assert X.shape == (N,5) and Z.shape == (N,50)
    BAGS = np.ascontiguousarray(np.loadtxt("inputs/bags.csv",delimiter=",",dtype=np.int32))
    assert BAGS.shape == (100,N)
    rng = np.random.default_rng(20261127)
    ORDERS = [rng.permutation(N) for _ in range(199)]
    D = kendall_distances(Z)
    native = ctypes.CDLL(str(Path('scan.so').resolve())).fit_tree
    dptr = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    iptr = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    native.argtypes = [ctypes.c_int,ctypes.c_int,dptr,dptr,iptr,iptr,ctypes.c_int,iptr,iptr,dptr,dptr]
    native.restype = None


    a,b = np.random.default_rng(20261206).integers(N,size=(256,2)).T
    margin = D[a,b]-D[:,a]
    offset = np.median(D[np.triu_indices(N,1)])
    banks = {f"SBF_{h}":np.ascontiguousarray(expit(margin/h)-.5) for h in (.1,.2,.3,.4,.5)}
    banks["BF"] = np.ascontiguousarray(D[:,a] <= D[a,b]+offset,dtype=float)


def forest(x,f,method,audit=False):
    start = perf_counter()
    order = np.ascontiguousarray(np.argsort(x.T,axis=1,kind='stable'),dtype=np.int32)
    counts = np.zeros((100,16),dtype=np.int32)
    splits = np.zeros_like(counts)
    gains = np.zeros(counts.shape)
    cuts = np.zeros(counts.shape)
    q = f.shape[1]
    for b,bag in enumerate(BAGS):
        native(N,q,f,x,order,bag,int(method=='BF'),counts[b],splits[b],cuts[b],gains[b])
    elapsed = perf_counter()-start
    imp = np.bincount(splits.ravel(),weights=(counts*gains).ravel(),minlength=6)[1:]/(100*N)
    if audit:
        independent = 0.

        for b,bag in enumerate(BAGS):
            nodes = {1:np.sort(bag)}
            independent += np.var(f[bag],axis=0).mean()/100
            for path in range(1,16):
                if path not in nodes:
                    assert counts[b,path]==0
                    continue
                ids = nodes[path]
                assert counts[b,path]==len(ids)
                j = splits[b,path]-1
                if j >= 0:
                    left = x[ids,j] < cuts[b,path]
                    assert min(left.sum(),(~left).sum())>=20
                    nodes[2*path], nodes[2*path+1] = ids[left], ids[~left]
                    delta = f[ids[left]].mean(0)-f[ids[~left]].mean(0)
                    direct = left.mean()*(~left).mean()*np.mean(delta**2)
                    np.testing.assert_allclose(direct,gains[b,path],atol=1e-14,rtol=1e-10)
                    if b==0:
                        # Exhaustive direct child means for all distinct admissible cuts.
                        best = 0.
                        for k in range(5):
                            for v in np.unique(x[ids,k])[1:]:
                                side = x[ids,k]<v
                                if min(side.sum(), (~side).sum()) <20: continue
                                diff = f[ids[side]].mean(0)-f[ids[~side]].mean(0)
                                best = max(best, side.mean()*(~side).mean()*np.mean(diff**2))
                        np.testing.assert_allclose(gains[b,path],best,atol=1e-14,rtol=1e-10)
                else:
                    independent -= len(ids)*np.var(f[ids],axis=0).mean()/(N*100)
        np.testing.assert_allclose(imp.sum(),independent,atol=1e-13,rtol=1e-9)
        if method=='SBF':
            table('si_single_first_tree.csv',(dict(path=p,n=counts[0,p],feature=splits[0,p],
                      cut=cuts[0,p] if splits[0,p] else '',gain=gains[0,p]) for p in range(1,16) if counts[0,p]))
    roots = np.bincount(splits[:,1],minlength=6)
    assert roots.sum()==100 and np.isfinite(imp).all()
    return imp,roots,int(splits[0,1]),cuts[0,1],elapsed


def gfr():
    model = fit_external(X,Z,'GlobalFrechet')
    queries = [X]
    for order in ORDERS[:5]:
        for j in range(5):
            x = X.copy()
            x[:,j] = X[order,j]
            queries.append(x)
    unique,index = np.unique(np.vstack(queries),axis=0,return_inverse=True)
    pred = model.predict(unique)[index.ravel()]
    loss = d2(np.tile(Z,(len(queries),1)), pred).reshape(len(queries),N).mean(1)
    delta = (loss[1:]-loss[0]).reshape(5,5)
    table('gfr.csv',[dict(group=g,n=N,permutations=5,baseline_loss=loss[0],importance=delta[:,j].mean(),
                 **{f'difference_{r+1}':delta[r,j] for r in range(5)}) for j,g in enumerate(GROUPS)])


def importance(x,observed=False):
    result = {}
    for key,f in banks.items():
        method = key.split("_")[0]
        imp,roots,*_ = forest(x,f,method,audit=observed and key=="SBF_0.1")
        result[key] = imp
        if observed and key=="SBF_0.1":
            table("roots.csv",[dict(group=g,count=roots[j+1]) for j,g in enumerate(GROUPS)])
    # Replay the original bootstrap sets and two-means RNG states with all five candidates.
    xx,zz = _training(x,Z)
    args = (xx,zz,zz[0],20261120,100,3)
    starts = _QiuForest(*args,3,20).starts
    result["RFWLCFR"] = _QiuForest(*args,5,20,replay=starts).gain_importance
    return result


def refit(job):
    j,r = job
    x = X.copy()
    x[:,j] = X[ORDERS[r],j]
    return {key:v.sum() for key,v in importance(x).items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--observed-only",action="store_true")
    args = parser.parse_args()
    setup(args.data)
    observed = importance(X,True)
    draw(AGG)
    gfr()
    table("importance.csv",[dict(method=k,group=g,score=v[j],rank=rankdata(-v)[j])
          for k,v in observed.items() for j,g in enumerate(GROUPS)])
    if not args.observed_only:
        jobs = [(j,r) for j in range(5) for r in range(199)]
        if args.workers == 1:
            values = list(map(refit,jobs))
        else:
            with get_context("fork").Pool(args.workers) as pool:
                values = pool.map(refit,jobs)
        rows = []
        for k,v in observed.items():
            totals = np.array([row[k] for row in values]).reshape(5,199)
            for g,count in zip(GROUPS,(totals >= v.sum()).sum(1)):
                rows.append(dict(method=k,group=g,exceedances=count,tail=(1+count)/200))
        table("permutation.csv",rows)
