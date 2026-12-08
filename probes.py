"""Load the saved probes and score features. No model needed here, just numpy."""
import json

import numpy as np

COMBOS = {"prompting + J-lens": ("prompting", "J-lens"), "prompting + raw probe": ("prompting", "raw probe")}


def load(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def presence(top_ids, width):
    """1 for every top-50 token the probe knows about, 0 otherwise."""
    x = np.zeros(width, dtype=np.float32)
    ids = np.asarray(top_ids, dtype=np.int64)
    x[ids[ids < width]] = 1.0
    return x


def scores(p, raw_h, ll_top, jl_top, judge):
    """Same numbers as clf.decision_function in 06_train_probes.py."""
    out = {"prompting": float(judge)}
    z = (np.asarray(raw_h, dtype=np.float64) - p["raw_mean"]) / p["raw_scale"]
    out["raw probe"] = float(z @ p["raw_coef"] + p["raw_intercept"])
    out["logit lens"] = float(presence(ll_top, len(p["ll_coef"])) @ p["ll_coef"] + p["ll_intercept"])
    out["J-lens"] = float(presence(jl_top, len(p["jl_coef"])) @ p["jl_coef"] + p["jl_intercept"])
    for name, (a, b) in COMBOS.items():
        za = (out[a] - p[f"mean_{a}"]) / p[f"std_{a}"]
        zb = (out[b] - p[f"mean_{b}"]) / p[f"std_{b}"]
        out[name] = float(za + zb)
    return out


def jlens_reasons(p, jl_top, k=5):
    """The top-50 J-lens words that pushed the J-lens probe hardest, with their weights."""
    w = p["jl_coef"]
    ids = [int(t) for t in jl_top if int(t) < len(w)]
    return sorted(((t, float(w[t])) for t in set(ids)), key=lambda x: -abs(x[1]))[:k]
