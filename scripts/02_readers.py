"""Run the two reader agents once per (question, partition). Extraction is cached and charged once
per simulated run. Usage: 02_readers.py [--limit N]"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from esqa.agents import parse_reader, reader_prompt  # noqa: E402
from esqa.common import (READER_NAMES, SEEDS, WORK, dev_sample, forced_partition, jdump,  # noqa: E402
                         partition, support_status, train_samples)
from esqa.llm import chat_many  # noqa: E402


def settings():
    """(name, examples, partition function) for every reader setting we need."""
    dev = dev_sample()
    _, tune = train_samples()
    out = [(f"dev_s{s}", dev, (lambda s: lambda ex: partition(ex, s))(s)) for s in SEEDS]
    out.append(("tune_s0", tune, lambda ex: partition(ex, 0)))
    out.append(("dev_coloc", dev, lambda ex: forced_partition(ex, 0, True)))
    out.append(("dev_split", dev, lambda ex: forced_partition(ex, 0, False)))
    return out


def run(name, exs, pfn, limit=None):
    exs = exs[:limit] if limit else exs
    jobs, meta = [], []
    for ex in exs:
        part = pfn(ex)
        for r, idxs in zip(READER_NAMES, part):
            paras = [ex["paragraphs"][i] for i in idxs]
            jobs.append(dict(messages=reader_prompt(ex["question"], paras), max_tokens=1024, json_mode=True,
                             tag=f"reader:{name}"))
            meta.append((ex, r, idxs, paras, part))
    res = chat_many(jobs, desc=f"readers {name}")
    out = {}
    for (ex, r, idxs, paras, part), rec in zip(meta, res):
        recs, n_bad = parse_reader(rec["text"], paras)
        d = out.setdefault(ex["id"], {"partition": part, "status": support_status(ex, part), "readers": {}})
        d["readers"][r] = {"records": recs, "n_invalid": n_bad, "finish": rec["finish"],
                           "prompt_tokens": rec["prompt_tokens"], "completion_tokens": rec["completion_tokens"],
                           "cache_hit_tokens": rec["cache_hit_tokens"]}
    jdump(out, os.path.join(WORK, f"readers_{name}.json"))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--only")
    a = ap.parse_args()
    for name, exs, pfn in settings():
        if a.only and name not in a.only.split(","):
            continue
        out = run(name, exs, pfn, a.limit)
        n = sum(len(v["readers"][r]["records"]) for v in out.values() for r in v["readers"])
        print(f"{name}: {len(out)} questions, {n/len(out):.1f} records/question", flush=True)
