"""Closed-book control on the same 1,000 dev questions: the answering agent with the identical prompt,
decoding and model, but both evidence messages empty ("(none)"). Separates parametric knowledge from
evidence-attributable accuracy."""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from esqa.agents import answer_prompt, parse_answer  # noqa: E402
from esqa.common import LLM_MODEL, WORK, dev_sample, em, f1, serialize  # noqa: E402
from esqa.llm import chat_many  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=LLM_MODEL)
    a = ap.parse_args()
    exs = dev_sample()
    jobs, meta = [], []
    for ex in exs:
        jobs.append(dict(messages=answer_prompt(ex["question"], serialize("A", []), serialize("B", [])),
                         max_tokens=64, json_mode=True, model=a.model, tag=f"closed:{"hotpot"}"))
        meta.append((ex, "closed_book"))
    res = chat_many(jobs, desc=f"baselines {"hotpot"} {a.model}")
    rows = []
    for (ex, m), r in zip(meta, res):
        p = parse_answer(r["text"])
        rows.append(dict(dataset="hotpot", model=a.model, qid=ex["id"], type=ex["type"], method=m, pred=p,
                         gold=ex["answer"], em=em(p, ex["answer"]), f1=f1(p, ex["answer"]),
                         ans_in=r["prompt_tokens"], ans_out=r["completion_tokens"], cache_hit=r["cache_hit_tokens"]))
    df = pd.DataFrame(rows)
    tag = a.model.replace("deepseek-", "")
    df.to_parquet(os.path.join(WORK, f"baselines_{"hotpot"}_{tag}.parquet"))
    print(df.groupby(["method", "type"])[["em", "f1", "ans_in"]].mean().round(3))
    print(df.groupby("method")[["em", "f1", "ans_in"]].mean().round(3))


if __name__ == "__main__":
    main()
