"""Tune the MMR redundancy penalty (lambda) per budget on held-out TRAINING questions, using the
readers' actual candidate pools (seed-0 partition). Objective: proportion of questions retaining
all annotated support after selection; ties broken by supporting-sentence recall, then smaller lambda.
Done separately for learned relevance (lr_mmr) and for cosine relevance (cos_mmr, ablation)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from esqa.common import BUDGETS, WORK, jdump, jload, train_samples, valid_sf  # noqa: E402
from esqa.select import select  # noqa: E402
from esqa.store import Store  # noqa: E402

LAMBDAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]


def main():
    _, tune = train_samples()
    exs = {e["id"]: e for e in tune}
    rd = jload(os.path.join(WORK, "readers_tune_s0.json"))
    st = Store("tune")
    pre = {}
    for qid, v in rd.items():
        for r, rr in v["readers"].items():
            recs = [tuple(x) for x in rr["records"]]
            pre[(qid, r)] = (recs,) + st.get(qid, recs)
    res = {}
    for method in ["lr_mmr", "cos_mmr"]:
        res[method] = {}
        for B in BUDGETS:
            grid = []
            for lam in LAMBDAS:
                full, rec = [], []
                for qid in rd:
                    sf = set(valid_sf(exs[qid]))
                    got = set()
                    for r in ("A", "B"):
                        recs, q, E, p = pre[(qid, r)]
                        idx = select(method, r, recs, B // 2, qvec=q, E=E, prob=p, lam=lam)
                        got |= {(recs[i][0], recs[i][1]) for i in idx}
                    full.append(sf <= got)
                    rec.append(len(sf & got) / len(sf))
                grid.append((float(np.mean(full)), float(np.mean(rec)), -lam, lam))
            best = max(grid)
            res[method][str(B)] = {"lambda": best[3], "full": best[0], "recall": best[1],
                                   "grid": [{"lambda": g[3], "full": g[0], "recall": g[1]} for g in grid]}
            print(method, B, "best lambda", best[3], "full %.3f recall %.3f" % best[:2], flush=True)
    jdump(res, os.path.join(WORK, "mmr_tuning.json"))


if __name__ == "__main__":
    main()
