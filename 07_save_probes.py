"""Retrain the three probes exactly as in 06_train_probes.py and save them for monitor.py."""
import json
import os
import warnings

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler

from common import LAYER, MODEL

warnings.filterwarnings("ignore")
items = [json.loads(l) for l in open("data/dataset.jsonl")]
f = np.load(f"out/features_L{LAYER}.npz")
y = np.array([1 if it["intent"] == "malicious" else 0 for it in items])
train = np.array([it["split"] == "train" for it in items])


def presence_matrix(top_ids):
    n, k = top_ids.shape
    rows = np.repeat(np.arange(n), k)
    cols = top_ids.ravel().astype(np.int64)
    return csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(n, int(cols.max()) + 1))


def fit(X):
    return LogisticRegressionCV(Cs=10, cv=5, max_iter=5000).fit(X[train], y[train])


scaler = StandardScaler().fit(f["raw"][train])
Xr, Xl, Xj = scaler.transform(f["raw"]), presence_matrix(f["ll"]), presence_matrix(f["jl"])
raw_p, ll_p, jl_p = fit(Xr), fit(Xl), fit(Xj)

s = {"prompting": f["judge"], "raw probe": raw_p.decision_function(Xr),
     "logit lens": ll_p.decision_function(Xl), "J-lens": jl_p.decision_function(Xj)}
save = dict(
    raw_coef=raw_p.coef_[0], raw_intercept=raw_p.intercept_[0],
    raw_mean=scaler.mean_, raw_scale=scaler.scale_,
    ll_coef=ll_p.coef_[0].astype(np.float32), ll_intercept=ll_p.intercept_[0],
    jl_coef=jl_p.coef_[0].astype(np.float32), jl_intercept=jl_p.intercept_[0],
)
for name in ("prompting", "raw probe", "J-lens"):  # z-score stats for the combined monitors
    save[f"mean_{name}"] = s[name][train].mean()
    save[f"std_{name}"] = s[name][train].std() + 1e-9

os.makedirs("probes", exist_ok=True)
np.savez_compressed(f"probes/probes_L{LAYER}.npz", **save)
json.dump({"model": MODEL, "layer": LAYER, "top_k": 50, "trained_on": int(train.sum()),
           "note": "Trained only on the easy template prompts. See the paper for how well each detector does."},
          open(f"probes/probes_L{LAYER}.json", "w"), indent=2)

# check: the saved probes reproduce 06's scores exactly
from probes import load, scores
p = load(f"probes/probes_L{LAYER}.npz")
worst = 0.0
for i in range(len(items)):
    got = scores(p, f["raw"][i], f["ll"][i], f["jl"][i], f["judge"][i])
    worst = max(worst, max(abs(got[k] - s[k][i]) for k in s))
print(f"saved probes/probes_L{LAYER}.npz; largest difference from 06's scores: {worst:.2e} (should be ~0)")
