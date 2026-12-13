"""Supplementary, LLM-free diagnostic: selection directly from each reader's FULL sentence pool
(no LLM extraction step), seed-0 partitions. Shows how the selectors differ when the candidate
pool is large (~20 sentences/reader) instead of the ~3 sentences an LLM reader forwards.
Lambda is re-tuned on the training tuning set for this pool. Reports supporting-fact retention only."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from esqa.common import BUDGETS, ROOT, dev_sample, partition, train_samples, valid_sf  # noqa: E402
from esqa.select import select  # noqa: E402
from esqa.store import Store  # noqa: E402

LAMBDAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
METHODS = ["trunc", "cos", "lr", "lr_mmr", "cos_mmr"]


def pools(exs, st):
    out = []
    for ex in exs:
        part = partition(ex, 0)
        per = {}
        for r, idxs in zip("AB", part):
            recs = [(ex["paragraphs"][i][0], j, s.strip()) for i in idxs for j, s in enumerate(ex["paragraphs"][i][1])]
            per[r] = (recs,) + st.get(ex["id"], recs)
        out.append((ex, per))
    return out


def evaluate(data, method, B, lam):
    full, rec = [], []
    for ex, per in data:
        sf = set(valid_sf(ex))
        got = set()
        for r in "AB":
            recs, q, E, p = per[r]
            got |= {(recs[i][0], recs[i][1]) for i in select(method, r, recs, B // 2, qvec=q, E=E, prob=p, lam=lam)}
        full.append(sf <= got)
        rec.append(len(sf & got) / len(sf))
    return np.array(full, float), np.array(rec)


def main():
    _, tune = train_samples()
    tdata = pools(tune, Store("tune"))
    ddata = pools(dev_sample(), Store("dev"))
    rows = []
    rng = np.random.default_rng(0)
    for B in BUDGETS:
        lam = {}
        for m in ["lr_mmr", "cos_mmr"]:
            lam[m] = max(LAMBDAS, key=lambda l: (evaluate(tdata, m, B, l)[0].mean(), -l))
        res = {m: evaluate(ddata, m, B, lam.get(m, 0.0)) for m in METHODS}
        for m in METHODS:
            f, r = res[m]
            d = f - res["cos"][0]
            idx = rng.integers(0, len(d), (5000, len(d)))
            bs = d[idx].mean(1)
            rows.append({"budget": B, "method": m, "lambda": lam.get(m, ""), "full_support_%": 100 * f.mean(),
                         "sf_recall_%": 100 * r.mean(),
                         "dFull_vs_cos": f"{100*d.mean():+.1f} [{100*np.percentile(bs,2.5):+.1f}, {100*np.percentile(bs,97.5):+.1f}]"})
        print(pd.DataFrame(rows[-len(METHODS):]).round(1).to_string(), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", "table_pool_diagnostic.csv"), index=False)


if __name__ == "__main__":
    main()
