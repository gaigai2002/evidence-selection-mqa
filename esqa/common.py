"""Shared configuration, data loading, partitioning, tokenization and message serialization."""
import hashlib
import json
import os
import random
import re
import string
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("ESQA_DATA", os.path.join(ROOT, "data"))
WORK = os.path.join(ROOT, "work")
os.makedirs(WORK, exist_ok=True)

PROPOSAL_BUDGETS = [250, 500, 1000, 2000]
BUDGETS = [100, 175, 250, 500, 1000, 2000]  # 100 and 175 added: extracted evidence averages ~280 tokens
SEEDS = [0, 1, 2]
N_DEV = 1000
DEV_SAMPLE_SEED = 13
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
TOKENIZER_REPO = "deepseek-ai/DeepSeek-V3"  # tokenizer used to count message tokens
LLM_MODEL = "deepseek-chat"  # non-thinking mode; served as deepseek-flash (Dec 2026)
READER_NAMES = ["A", "B"]


# ----------------------------------------------------------------------------- data
def _to_example(row):
    ctx = row["context"]
    paras = [(str(t), [str(s) for s in sents]) for t, sents in zip(ctx["title"], ctx["sentences"])]
    sf = row["supporting_facts"]
    sfs = sorted({(str(t), int(i)) for t, i in zip(sf["title"], sf["sent_id"])})
    return {"id": row["id"], "question": row["question"], "answer": row["answer"], "type": row["type"],
            "level": row["level"], "paragraphs": paras, "sf": sfs}


@lru_cache(None)
def load_split(split):
    if split == "dev":
        df = pd.read_parquet(os.path.join(DATA_DIR, "validation-00000-of-00001.parquet"))
    else:
        df = pd.concat([pd.read_parquet(os.path.join(DATA_DIR, f"train-0000{i}-of-00002.parquet")) for i in (0, 1)],
                       ignore_index=True)
    return [_to_example(r) for r in df.to_dict("records")]


def valid_sf(ex):
    """Supporting facts whose sentence actually exists in the context (a few labels point past the end)."""
    lens = {t: len(s) for t, s in ex["paragraphs"]}
    return [(t, i) for t, i in ex["sf"] if t in lens and i < lens[t]]


def dev_sample():
    dev = [e for e in load_split("dev") if len(e["paragraphs"]) == 10]
    rng = random.Random(DEV_SAMPLE_SEED)
    return rng.sample(dev, N_DEV)


def train_samples(n_train=8000, n_tune=300, seed=7):
    """Disjoint training-set samples for fitting the scorer and for tuning the MMR penalty.
    Only 'hard' questions with 10 paragraphs are used, to match the dev distribution."""
    tr = [e for e in load_split("train") if e["level"] == "hard" and len(e["paragraphs"]) == 10]
    rng = random.Random(seed)
    rng.shuffle(tr)
    return tr[:n_train], tr[n_train:n_train + n_tune]


def partition(ex, seed):
    """Seeded random disjoint split of the paragraphs into two readers (5/5)."""
    h = int(hashlib.sha256(f"{ex['id']}|{seed}".encode()).hexdigest()[:12], 16)
    rng = random.Random(h)
    idx = list(range(len(ex["paragraphs"])))
    rng.shuffle(idx)
    k = (len(idx) + 1) // 2
    return sorted(idx[:k]), sorted(idx[k:])


def forced_partition(ex, seed, colocate):
    """Diagnostic partition: put both gold paragraphs with the same reader (colocate=True) or
    one with each reader (colocate=False); the remaining distractors are split at random."""
    gold_titles = {t for t, _ in ex["sf"]}
    gold = [i for i, (t, _) in enumerate(ex["paragraphs"]) if t in gold_titles]
    other = [i for i in range(len(ex["paragraphs"])) if i not in gold]
    h = int(hashlib.sha256(f"{ex['id']}|forced|{seed}".encode()).hexdigest()[:12], 16)
    rng = random.Random(h)
    rng.shuffle(other)
    rng.shuffle(gold)
    half = len(ex["paragraphs"]) // 2
    if colocate:
        a = gold + other[: half - len(gold)]
    else:
        a = gold[:1] + other[: half - 1]
    b = [i for i in range(len(ex["paragraphs"])) if i not in a]
    if rng.random() < 0.5:
        a, b = b, a
    return sorted(a), sorted(b)


def support_status(ex, part):
    gold_titles = {t for t, _ in ex["sf"]}
    owners = set()
    for r, idxs in enumerate(part):
        for i in idxs:
            if ex["paragraphs"][i][0] in gold_titles:
                owners.add(r)
    return "colocated" if len(owners) == 1 else "split"


# ----------------------------------------------------------------------------- tokens
@lru_cache(None)
def tokenizer():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    return Tokenizer.from_file(hf_hub_download(TOKENIZER_REPO, "tokenizer.json"))


def ntok(text):
    return len(tokenizer().encode(text, add_special_tokens=False).ids)


# ----------------------------------------------------------------------------- messages
def record_line(title, sid, text):
    return f"[{title} #{sid}] {text.strip()}"


def header(reader):
    return f"Evidence from reader {reader}:"


def serialize(reader, records):
    """records: list of (title, sid, text) in fixed source order."""
    if not records:
        return header(reader) + "\n(none)"
    return header(reader) + "\n" + "\n".join(record_line(*r) for r in records)


# ----------------------------------------------------------------------------- metrics (official HotpotQA)
def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em(pred, gold):
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1(pred, gold):
    p, g = normalize_answer(pred), normalize_answer(gold)
    if p in ("yes", "no", "noanswer") or g in ("yes", "no", "noanswer"):
        if p != g:
            return 0.0
    pt, gt = p.split(), g.split()
    common = Counter(pt) & Counter(gt)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    prec, rec = ns / len(pt), ns / len(gt)
    return 2 * prec * rec / (prec + rec)


def jdump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f)


def jload(path):
    with open(path) as f:
        return json.load(f)
