"""Fit the logistic relevance scorer on frozen question-sentence embedding features using
training-set supporting-fact labels only. Also embeds the dev sample and the tuning set."""
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from esqa.common import WORK, dev_sample, jdump, train_samples, valid_sf  # noqa: E402
from esqa.select import embed, features, sent_text  # noqa: E402


def embed_set(exs, name):
    path = os.path.join(WORK, f"emb_{name}.npz")
    if os.path.exists(path):
        return dict(np.load(path, allow_pickle=True))
    t0 = time.time()
    keys, texts, labels, qidx = [], [], [], []
    for qi, ex in enumerate(exs):
        sf = set(valid_sf(ex))
        for t, sents in ex["paragraphs"]:
            for i, s in enumerate(sents):
                keys.append(f"{ex['id']}|{t}|{i}")
                texts.append(sent_text(t, s))
                labels.append(int((t, i) in sf))
                qidx.append(qi)
    S = embed(texts)
    Q = embed([ex["question"] for ex in exs], query=True)
    out = dict(keys=np.array(keys), S=S, Q=Q, y=np.array(labels), qidx=np.array(qidx),
               qids=np.array([ex["id"] for ex in exs]), secs=time.time() - t0)
    np.savez(path, **out)
    print(f"embedded {name}: {len(texts)} sentences in {time.time()-t0:.0f}s", flush=True)
    return out


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score

    tr, tune = train_samples()
    dev = dev_sample()
    jdump({"train_ids": [e["id"] for e in tr], "tune_ids": [e["id"] for e in tune],
           "dev_ids": [e["id"] for e in dev]}, os.path.join(WORK, "splits.json"))
    d_tr = embed_set(tr, "train")
    d_tu = embed_set(tune, "tune")
    embed_set(dev, "dev")

    def X(d):
        return np.vstack([features(d["Q"][qi], d["S"][d["qidx"] == qi]) for qi in range(len(d["Q"]))])

    Xtr, ytr = X(d_tr), d_tr["y"]
    Xtu, ytu = X(d_tu), d_tu["y"]
    best = None
    for C in [0.01, 0.1, 1.0]:
        t0 = time.time()
        clf = LogisticRegression(C=C, max_iter=2000, class_weight=None)
        clf.fit(Xtr, ytr)
        p = clf.predict_proba(Xtu)[:, 1]
        auc, ap = roc_auc_score(ytu, p), average_precision_score(ytu, p)
        print(f"C={C}: tune AUC={auc:.4f} AP={ap:.4f} fit {time.time()-t0:.0f}s", flush=True)
        if best is None or ap > best[0]:
            best = (ap, C, clf, auc, time.time() - t0)
    # cosine baseline on the same held-out set, for reference
    cos = Xtu[:, -1]
    stats = {"C": best[1], "tune_AP": best[0], "tune_AUC": best[3], "fit_seconds": best[4],
             "cos_tune_AUC": roc_auc_score(ytu, cos), "cos_tune_AP": average_precision_score(ytu, cos),
             "n_train_questions": len(tr), "n_train_sentences": int(len(ytr)), "pos_rate": float(ytr.mean()),
             "embed_seconds_train": float(d_tr["secs"])}
    print(stats)
    jdump(stats, os.path.join(WORK, "scorer_stats.json"))
    with open(os.path.join(WORK, "scorer.pkl"), "wb") as f:
        pickle.dump(best[2], f)


if __name__ == "__main__":
    main()
