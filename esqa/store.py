"""Lookup of precomputed sentence/question embeddings and scorer probabilities."""
import os
import pickle

import numpy as np

from .common import WORK
from .select import features


class Store:
    def __init__(self, name):
        d = np.load(os.path.join(WORK, f"emb_{name}.npz"), allow_pickle=True)
        self.S, self.Q = d["S"], d["Q"]
        self.row = {k: i for i, k in enumerate(d["keys"])}
        self.qrow = {q: i for i, q in enumerate(d["qids"])}
        with open(os.path.join(WORK, "scorer.pkl"), "rb") as f:
            self.clf = pickle.load(f)

    def get(self, qid, recs):
        """Returns qvec, E (n,d), prob (n,) for a reader's records."""
        q = self.Q[self.qrow[qid]]
        if not recs:
            return q, np.zeros((0, self.S.shape[1]), np.float32), np.zeros(0)
        E = self.S[[self.row[f"{qid}|{t}|{i}"] for t, i, _ in recs]]
        prob = self.clf.predict_proba(features(q, E))[:, 1]
        return q, E, prob
