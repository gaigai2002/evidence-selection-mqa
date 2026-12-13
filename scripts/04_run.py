"""Main experiment: build each reader's transmitted message under every method x budget, run the
summarizer where needed and the answering agent, and log per-condition metrics and token accounting.

Methods
  all      every extracted sentence, uncapped (reference)
  trunc    budget-matched source-order prefix (truncation)
  cos      cosine similarity ranking, whole records that fit
  summ     question-focused LLM summary per reader; if it exceeds the per-reader limit the summarizer is
           asked to rewrite it shorter (up to 3 rewrites), and only then hard-truncated
  lr_mmr   logistic relevance + MMR redundancy penalty (proposed)
  lr       ablation: logistic relevance, no redundancy penalty
  cos_mmr  ablation: cosine relevance (no learned scorer) + MMR penalty
Each reader gets half of the total budget; header, source ids and newlines are counted.
"""
import argparse
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from esqa.agents import (answer_prompt, cited_ids, enforce_limit, parse_answer,  # noqa: E402
                         summ_prompt)
from esqa.common import (BUDGETS, READER_NAMES, SEEDS, WORK, dev_sample, em, f1, header,  # noqa: E402
                         jload, ntok, serialize, valid_sf)
from esqa.llm import chat_many  # noqa: E402
from esqa.select import select  # noqa: E402
from esqa.store import Store  # noqa: E402

EXTRACTIVE = ["trunc", "cos", "lr_mmr", "lr", "cos_mmr"]
MAX_REWRITES = 3


def rewrite_msg(n, limit, words):
    """Target word count scales the previous length by limit/n with a safety margin, because the model
    cannot count tokens reliably."""
    target = max(8, int(words * limit / n * 0.8))
    return (f"That summary is {n} tokens long (including the message header), but the hard limit is {limit} tokens. "
            f"Rewrite it in at most {target} words, citations included. Keep the "
            "facts most needed to answer the question, with their [Title #n] citations; drop less important "
            "details. Output only the rewritten summary.")


def build(setting, methods, with_summ, limit=None):
    dev = {e["id"]: e for e in dev_sample()}
    rd = jload(os.path.join(WORK, f"readers_{setting}.json"))
    lam = {m: {int(b): v["lambda"] for b, v in d.items()} for m, d in jload(os.path.join(WORK, "mmr_tuning.json")).items()}
    st = Store("dev")
    qids = list(rd)[:limit] if limit else list(rd)

    conds = []  # one per (qid, method, budget)
    sel_secs = 0.0
    for qid in qids:
        ex, v = dev[qid], rd[qid]
        per = {}
        for r in READER_NAMES:
            recs = [tuple(x) for x in v["readers"][r]["records"]]
            q, E, p = st.get(qid, recs)
            per[r] = (recs, q, E, p)
        conds.append(dict(qid=qid, method="all", budget=None,
                          sel={r: list(range(len(per[r][0]))) for r in READER_NAMES}))
        for B in BUDGETS:
            for m in methods:
                t0 = time.time()
                sel = {}
                for r in READER_NAMES:
                    recs, q, E, p = per[r]
                    sel[r] = select(m, r, recs, B // 2, qvec=q, E=E, prob=p, lam=lam.get(m, {}).get(B, 0.0))
                sel_secs += time.time() - t0
                conds.append(dict(qid=qid, method=m, budget=B, sel=sel))
            if with_summ:
                conds.append(dict(qid=qid, method="summ", budget=B, sel=None))

    # --- summarizer calls
    summ_jobs, summ_idx = [], []
    for ci, c in enumerate(conds):
        if c["method"] != "summ":
            continue
        for r in READER_NAMES:
            recs = [tuple(x) for x in rd[c["qid"]]["readers"][r]["records"]]
            if recs:
                summ_jobs.append(dict(messages=summ_prompt(dev[c["qid"]]["question"], recs, c["budget"] // 2),
                                      max_tokens=max(64, c["budget"]), tag=f"summ:{setting}"))
                summ_idx.append((ci, r))
    summ_res = chat_many(summ_jobs, desc=f"summ {setting}") if summ_jobs else []
    # rewrite over-long summaries (up to MAX_REWRITES rounds) instead of hard-truncating them
    state = {k: {"msgs": j["messages"], "text": v["text"], "in": v["prompt_tokens"], "out": v["completion_tokens"],
                 "hit": v["cache_hit_tokens"], "rewrites": 0, "limit": conds[k[0]]["budget"] // 2,
                 "mt": j["max_tokens"]}
             for k, j, v in zip(summ_idx, summ_jobs, summ_res)}
    for rnd in range(MAX_REWRITES):
        todo = [k for k, st_ in state.items() if ntok(header(k[1]) + "\n" + st_["text"].strip()) > st_["limit"]]
        print(f"  rewrite round {rnd+1}: {len(todo)} over-long summaries", flush=True)
        if not todo:
            break
        jobs = []
        for k in todo:
            st_ = state[k]
            n = ntok(header(k[1]) + "\n" + st_["text"].strip())
            st_["msgs"] = st_["msgs"] + [{"role": "assistant", "content": st_["text"]},
                                         {"role": "user", "content": rewrite_msg(n, st_["limit"], len(st_["text"].split()))}]
            jobs.append(dict(messages=st_["msgs"], max_tokens=st_["mt"], tag=f"summ_rewrite:{setting}"))
        for k, v in zip(todo, chat_many(jobs, desc=f"rewrite {setting}")):
            st_ = state[k]
            st_["text"], st_["rewrites"] = v["text"], st_["rewrites"] + 1
            st_["in"] += v["prompt_tokens"]
            st_["out"] += v["completion_tokens"]
            st_["hit"] += v["cache_hit_tokens"]
    summ_map = state

    # --- messages
    for ci, c in enumerate(conds):
        v = rd[c["qid"]]
        c["msgs"], c["summ_in"], c["summ_out"], c["overflow"], c["kept"] = {}, 0, 0, 0, {}
        c["summ_hit"], c["rewrites"] = 0, 0
        for r in READER_NAMES:
            recs = [tuple(x) for x in v["readers"][r]["records"]]
            if c["method"] == "summ":
                s = summ_map.get((ci, r))
                if s is None:
                    msg = serialize(r, [])
                    kept = set()
                else:
                    msg, over = enforce_limit(r, s["text"], c["budget"] // 2)
                    c["summ_in"] += s["in"]
                    c["summ_out"] += s["out"]
                    c["summ_hit"] += s["hit"]
                    c["rewrites"] += s["rewrites"]
                    c["overflow"] += int(over)
                    valid = {(t, i) for t, i, _ in recs}
                    kept = cited_ids(msg) & valid
            else:
                chosen = [recs[i] for i in c["sel"][r]]
                msg = serialize(r, chosen)
                kept = {(t, i) for t, i, _ in chosen}
            c["msgs"][r] = msg
            c["kept"][r] = kept

    ans = chat_many([dict(messages=answer_prompt(dev[c["qid"]]["question"], c["msgs"]["A"], c["msgs"]["B"]),
                          max_tokens=64, json_mode=True, tag=f"answer:{setting}") for c in conds],
                    desc=f"answer {setting}")

    rows = []
    for c, a in zip(conds, ans):
        ex, v = dev[c["qid"]], rd[c["qid"]]
        sf = set(valid_sf(ex))
        extracted = {(t, i) for r in READER_NAMES for t, i, _ in v["readers"][r]["records"]}
        kept = c["kept"]["A"] | c["kept"]["B"]
        pred = parse_answer(a["text"])
        rd_in = sum(v["readers"][r]["prompt_tokens"] for r in READER_NAMES)
        rd_out = sum(v["readers"][r]["completion_tokens"] for r in READER_NAMES)
        rows.append(dict(
            setting=setting, qid=c["qid"], type=ex["type"], status=v["status"], method=c["method"],
            budget=c["budget"] if c["budget"] else 0, pred=pred, gold=ex["answer"],
            em=em(pred, ex["answer"]), f1=f1(pred, ex["answer"]),
            tx_tokens=ntok(c["msgs"]["A"]) + ntok(c["msgs"]["B"]),
            tx_A=ntok(c["msgs"]["A"]), tx_B=ntok(c["msgs"]["B"]),
            n_gold=len(sf), gold_extracted=len(sf & extracted), gold_kept=len(sf & kept),
            sf_recall=len(sf & kept) / len(sf), full_support=float(sf <= kept),
            extract_recall=len(sf & extracted) / len(sf), extract_full=float(sf <= extracted),
            missing=sorted(f"{t}#{i}" for t, i in sf - kept), lost_in_selection=sorted(f"{t}#{i}" for t, i in (sf & extracted) - kept),
            reader_in=rd_in, reader_out=rd_out, summ_in=c["summ_in"], summ_out=c["summ_out"],
            ans_in=a["prompt_tokens"], ans_out=a["completion_tokens"], summ_overflow=c["overflow"],
            summ_rewrites=c["rewrites"], reader_hit=sum(v["readers"][r]["cache_hit_tokens"] for r in READER_NAMES),
            summ_hit=c["summ_hit"], ans_hit=a["cache_hit_tokens"],
            msg_A=c["msgs"]["A"], msg_B=c["msgs"]["B"]))
    df = pd.DataFrame(rows)
    df["total_tokens"] = df[["reader_in", "reader_out", "summ_in", "summ_out", "ans_in", "ans_out"]].sum(axis=1)
    df.to_parquet(os.path.join(WORK, f"results_{setting}{'_lim' if limit else ''}.parquet"))
    print(f"{setting}: {len(df)} rows, selection compute {sel_secs:.1f}s", flush=True)
    return df, sel_secs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--only")
    a = ap.parse_args()
    plan = [(f"dev_s{s}", EXTRACTIVE, True) for s in SEEDS] + \
           [("dev_coloc", ["trunc", "cos", "lr_mmr"], False), ("dev_split", ["trunc", "cos", "lr_mmr"], False)]
    timing = {}
    for setting, methods, summ in plan:
        if a.only and setting not in a.only.split(","):
            continue
        df, secs = build(setting, methods, summ, a.limit)
        timing[setting] = secs
        print(df.groupby(["method", "budget"])[["em", "f1", "sf_recall", "full_support", "tx_tokens"]].mean().round(3).to_string())
    if not a.limit:
        import json
        with open(os.path.join(WORK, "selection_timing.json"), "w") as f:
            json.dump(timing, f)
