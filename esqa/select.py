"""Sentence embeddings, the logistic relevance scorer, and the budgeted selection methods.

All selectors take one reader's candidate records (title, sid, text) in source order and a
per-reader token limit, choose whole records, and return them in the ORIGINAL source order,
so evidence order is fixed across methods; only membership changes.
"""
import numpy as np

from .common import EMBED_MODEL, header, ntok, record_line, serialize

QUERY_INSTR = "Represent this sentence for searching relevant passages: "
_model = None


def embedder():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _model


def sent_text(title, text):
    return f"{title}: {text.strip()}"


def embed(texts, query=False, bs=128):
    if query:
        texts = [QUERY_INSTR + t for t in texts]
    return embedder().encode(texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


def features(q, S):
    """q: (d,), S: (n,d) unit vectors -> frozen pairwise features."""
    Q = np.broadcast_to(q, S.shape)
    cos = (S @ q)[:, None]
    return np.hstack([Q * S, np.abs(Q - S), S, cos]).astype(np.float32)


# ----------------------------------------------------------------------------- budget packing
def rec_cost(r):
    return ntok(record_line(*r) + "\n")


def fits(reader, chosen, limit):
    return ntok(serialize(reader, chosen)) <= limit


def finalize(reader, recs, chosen, limit):
    """Sort chosen indices into source order; exact token check on the final serialized string."""
    chosen = sorted(chosen)
    while chosen and ntok(serialize(reader, [recs[i] for i in chosen])) > limit:
        chosen = chosen[:-1]
    return chosen


def greedy_pack(reader, recs, ranked_idx, limit):
    """Take records in rank order, skipping any that do not fit the remaining budget."""
    base = ntok(header(reader) + "\n")
    used, chosen = base, []
    for i in ranked_idx:
        c = rec_cost(recs[i])
        if used + c <= limit:
            chosen.append(i)
            used += c
    return finalize(reader, recs, chosen, limit)


def mmr_pack(reader, recs, rel, E, lam, limit):
    """Greedy MMR: argmax rel - lam * max_sim(selected), among records that still fit."""
    base = ntok(header(reader) + "\n")
    costs = [rec_cost(r) for r in recs]
    used, chosen = base, []
    remaining = set(range(len(recs)))
    maxsim = np.zeros(len(recs), dtype=np.float32)
    while remaining:
        cand = [i for i in remaining if used + costs[i] <= limit]
        if not cand:
            break
        score = {i: rel[i] - lam * maxsim[i] for i in cand}
        j = max(cand, key=lambda i: (score[i], -i))
        chosen.append(j)
        used += costs[j]
        remaining.discard(j)
        maxsim = np.maximum(maxsim, E @ E[j])
    return finalize(reader, recs, chosen, limit)


# ----------------------------------------------------------------------------- methods
def select(method, reader, recs, limit, qvec=None, E=None, prob=None, lam=0.0):
    """Returns list of selected indices into recs (source order).
    method in {all, trunc, cos, lr, lr_mmr, cos_mmr}."""
    n = len(recs)
    if n == 0:
        return []
    if method == "all":
        return list(range(n))
    if method == "trunc":  # source-order prefix: stop at the first record that does not fit
        base = ntok(header(reader) + "\n")
        used, chosen = base, []
        for i in range(n):
            c = rec_cost(recs[i])
            if used + c > limit:
                break
            chosen.append(i)
            used += c
        return finalize(reader, recs, chosen, limit)
    cos = E @ qvec
    if method == "cos":
        return greedy_pack(reader, recs, list(np.argsort(-cos, kind="stable")), limit)
    if method == "lr":
        return greedy_pack(reader, recs, list(np.argsort(-prob, kind="stable")), limit)
    if method == "lr_mmr":
        return mmr_pack(reader, recs, prob, E, lam, limit)
    if method == "cos_mmr":
        return mmr_pack(reader, recs, cos, E, lam, limit)
    raise ValueError(method)
