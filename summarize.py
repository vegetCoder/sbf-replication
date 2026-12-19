"""Aggregate simulation checkpoints, pairing methods within each replication."""
import json
from pathlib import Path

import pandas as pd
from scipy.stats import t

root = Path("results")


def load(group):
    return pd.DataFrame([row for path in sorted((root/group).glob("*.json"))
                         for row in json.loads(path.read_text())])


def summarize(group, keys, metrics):
    data = load(group)
    if not data.empty:
        means = data.groupby(keys, dropna=False)[metrics].mean()
        means["reps"] = data.groupby(keys, dropna=False).size()
        means.to_csv(root/f"{group}.csv")
    return data


summarize("selection", ["e","p","method","h","Q"], ["X1","X2","X3","X4","All","train"])
summarize("leaves", ["e","partition","method"], ["distance","common_loss"])
pred = summarize("prediction", ["e","method","policy","Q","h"],
                 ["distance","common_loss","root_match","fit_s","pred_s"])
if not pred.empty:
    main = pred.query("policy == 'forest' and (method != 'SBF' or (h == 0.1 and Q == 256))")
    intervals = []
    for e, group in main.groupby("e"):
        for metric in ["distance","common_loss"]:
            paired = group.pivot(index="rep",columns="method",values=metric)
            assert not paired.isna().any().any()
            for other in ["BF","RFWLCFR"]:
                d = paired.SBF - paired[other]
                if len(d) > 1:
                    half = t.ppf(.975,len(d)-1)*d.sem()
                    intervals.append(dict(e=e,loss=metric,comparison="SBF-"+other,
                                          reps=len(d),difference=d.mean(),
                                          lower=d.mean()-half,upper=d.mean()+half))
    if intervals:
        pd.DataFrame(intervals).to_csv(root/"paired.csv",index=False)
    full = load("complete")
    if not full.empty:
        matched = full.merge(main.query("method == 'SBF'"),on=["e","rep","input_hash"],
                             validate="one_to_one",suffixes=("_full","_sampled"))
        assert len(matched) == len(full)
        matched["speedup"] = matched.fit_s_full / matched.fit_s_sampled
        matched.groupby("e").speedup.agg(["mean","count"]).to_csv(root/"timing.csv")
