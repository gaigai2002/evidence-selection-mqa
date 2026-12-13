"""Meaning-survival audit for summaries (cited ids only measure provenance).

Primary criterion ("relevant"): does the message preserve the question-relevant information of each
gold fact? (An earlier, stricter whole-sentence criterion judged by deepseek-v4-pro in thinking mode is
kept in results/*_strict_thinking.csv; it penalizes dropping incidental details.)

Part A (full): a stronger judge, deepseek-v4-pro (non-thinking mode), checks EVERY summary condition of
seed 0 (1,000 questions x 6 budgets): for each gold supporting sentence the readers extracted, does the
two-reader summary message still convey its meaning? This gives judged SF recall / full-support
numbers for summarization that replace the citation-based ones.

Part B (calibration): on a stratified sample of 100 questions (type x budget 100/250/500), both the
strong judge and the original same-model judge (deepseek-chat) also rate the logistic+MMR extractive
message, where the truth is known (a kept sentence is verbatim, so kept => conveyed). This estimates
each judge's error rate and the agreement between judges.
Gold facts the readers never extracted are counted as lost (same as for extractive methods)."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from esqa.common import ROOT, WORK, dev_sample, valid_sf  # noqa: E402
from esqa.llm import chat_many  # noqa: E402

STRONG, WEAK = "deepseek-v4-pro:nothink", "deepseek-chat"
CRITERION = "relevant"  # "relevant": question-relevant content of each fact (primary); "strict": the whole sentence
OUT = os.path.join(ROOT, "results")
JUDGE_SYS_STRICT = ("You check whether facts survive compression. Given a message and a list of source facts, decide "
             "for each fact whether the message states the same information (paraphrase is fine; the key "
             "entities, relations, dates and numbers must be present and correct). Answer strictly in JSON.")


JUDGE_SYS_RELEVANT = (
    "You check whether evidence survives compression in a question-answering system. Given a question, a "
    "compressed message, and a list of source facts, decide for each fact whether the message preserves the "
    "information in that fact that is relevant to answering the question. Paraphrase is fine and incidental "
    "details that do not bear on the question (e.g. unrelated dates or descriptions) may be dropped, but every "
    "entity, relation, date, number or attribute from the fact that the question depends on must be present "
    "and correct in the message. Answer strictly in JSON.")


def judge_prompt(message, facts, question=None):
    lst = "\n".join(f"{k}. {f}" for k, f in enumerate(facts))
    if CRITERION == "strict":
        return [{"role": "system", "content": JUDGE_SYS_STRICT},
                {"role": "user", "content": f"Message:\n{message}\n\nFacts:\n{lst}\n\nReturn JSON: "
                                            '{"verdicts": [{"fact": <number>, "conveyed": true|false}, ...]}'}]
    return [{"role": "system", "content": JUDGE_SYS_RELEVANT},
            {"role": "user", "content": f"Question: {question}\n\nMessage:\n{message}\n\nFacts:\n{lst}\n\n"
                                        'Return JSON: {"verdicts": [{"fact": <number>, "conveyed": true|false}, ...]}'}]


def parse(text, n):
    try:
        v = {int(x["fact"]): bool(x["conveyed"]) for x in json.loads(text)["verdicts"]}
        return [v.get(k, False) for k in range(n)], True
    except Exception:
        return [False] * n, False


def facts_for(ex, all_msg):
    lookup = {t: s for t, s in ex["paragraphs"]}
    return [(t, i, lookup[t][i].strip()) for t, i in valid_sf(ex) if f"[{t} #{i}]" in all_msg]


def run_judge(items, model, tag, questions):
    """items: list of (key, message, facts); key[0] is the question id."""
    jobs = [dict(messages=judge_prompt(m, [f"({t}) {s}" for t, _, s in f], questions[k[0]]), json_mode=True,
                 model=model, max_tokens=600, tag=tag) for k, m, f in items]
    res = chat_many(jobs, workers=48, desc=tag)
    out = {}
    bad = 0
    for (k, m, f), r in zip(items, res):
        v, ok = parse(r["text"], len(f))
        bad += not ok
        out[k] = (v, r)
    print(f"{tag}: {len(items)} calls, {bad} unparsable", flush=True)
    return out


def main():
    dev = {e["id"]: e for e in dev_sample()}
    df = pd.read_parquet(os.path.join(WORK, "results_dev_s0.parquet"))
    allmsg = df[df.method == "all"].set_index("qid")
    # ---------------- Part A: strong judge on every summary condition (seed 0)
    summ = df[df.method == "summ"]
    items = []
    for r in summ.itertuples():
        ex = dev[r.qid]
        f = facts_for(ex, allmsg.loc[r.qid].msg_A + "\n" + allmsg.loc[r.qid].msg_B)
        if f:
            items.append(((r.qid, int(r.budget)), r.msg_A + "\n\n" + r.msg_B, f))
    qs = {q: e["question"] for q, e in dev.items()}
    res = run_judge(items, STRONG, "audit_full_relevant", qs)
    rows = []
    for r in summ.itertuples():
        ex = dev[r.qid]
        n_gold = len(valid_sf(ex))
        v = res.get((r.qid, int(r.budget)), ([], None))[0]
        rows.append({"qid": r.qid, "type": r.type, "budget": int(r.budget), "n_gold": n_gold, "judged_kept": sum(v),
                     "judged_sf_recall": sum(v) / n_gold, "judged_full": float(sum(v) == n_gold),
                     "cited_sf_recall": r.sf_recall, "cited_full": r.full_support, "f1": r.f1})
    a = pd.DataFrame(rows)
    a.to_csv(os.path.join(OUT, "audit_summary_judged_seed0.csv"), index=False)
    t = a.groupby("budget")[["judged_sf_recall", "cited_sf_recall", "judged_full", "cited_full", "f1"]].mean() * 100
    t.to_csv(os.path.join(OUT, "table_audit_summary_judged.csv"))
    print(t.round(1))
    tt = a.groupby(["type", "budget"])[["judged_sf_recall", "cited_sf_recall", "judged_full", "cited_full"]].mean() * 100
    tt.to_csv(os.path.join(OUT, "table_audit_summary_judged_by_type.csv"))

    # ---------------- Part B: calibration sample, both judges, summ and lr_mmr
    rng = np.random.default_rng(1)
    picks, used = [], set()
    for ty in ["bridge", "comparison"]:
        for b in [100, 250, 500]:
            cand = summ[(summ.budget == b) & (summ.type == ty) & (summ.gold_extracted > 0) & ~summ.qid.isin(used)]
            sel = cand.iloc[rng.permutation(len(cand))[: (17 if b != 500 else 16)]]
            used |= set(sel.qid)
            picks += [(q, b, ty) for q in sel.qid]
    cal_items, meta = [], []
    for q, b, ty in picks:
        ex = dev[q]
        f = facts_for(ex, allmsg.loc[q].msg_A + "\n" + allmsg.loc[q].msg_B)
        for meth in ["summ", "lr_mmr"]:
            row = df[(df.qid == q) & (df.method == meth) & (df.budget == b)].iloc[0]
            msg = row.msg_A + "\n\n" + row.msg_B
            cal_items.append(((q, b, meth), msg, f))
            meta.append((q, b, ty, meth, f, set(row.missing)))
    judged = {m: run_judge(cal_items, m, f"audit_cal_relevant_{m}", qs) for m in [STRONG, WEAK]}
    out = []
    for (q, b, ty, meth, f, missing) in meta:
        for k, (t_, i, s) in enumerate(f):
            out.append({"qid": q, "type": ty, "budget": b, "method": meth, "fact": f"{t_}#{i}",
                        "cited_or_kept": f"{t_}#{i}" not in missing,
                        "strong": judged[STRONG][(q, b, meth)][0][k], "weak": judged[WEAK][(q, b, meth)][0][k]})
    c = pd.DataFrame(out)
    c.to_csv(os.path.join(OUT, "audit_calibration_facts.csv"), index=False)
    summ_rows = []
    for meth, g in c.groupby("method"):
        for j in ["strong", "weak"]:
            r = {"method": meth, "judge": STRONG if j == "strong" else WEAK, "facts": len(g),
                 "conveyed_%": 100 * g[j].mean(), "cited_or_kept_%": 100 * g.cited_or_kept.mean(),
                 "cited_not_conveyed_%": 100 * (g.cited_or_kept & ~g[j]).mean(),
                 "conveyed_not_cited_%": 100 * (~g.cited_or_kept & g[j]).mean()}
            if meth == "lr_mmr":  # truth known: kept <=> conveyed
                kept = g.cited_or_kept
                r["false_negative_rate_%"] = 100 * (~g[j][kept]).mean()
                r["false_positive_rate_%"] = 100 * (g[j][~kept]).mean()
            summ_rows.append(r)
        agree = (g.strong == g.weak).mean() * 100
        po = agree / 100
        pe = g.strong.mean() * g.weak.mean() + (1 - g.strong.mean()) * (1 - g.weak.mean())
        summ_rows.append({"method": meth, "judge": "agreement strong vs weak", "facts": len(g),
                          "conveyed_%": agree, "cohen_kappa": (po - pe) / (1 - pe) if pe < 1 else np.nan})
    s = pd.DataFrame(summ_rows)
    s.to_csv(os.path.join(OUT, "table_audit_calibration.csv"), index=False)
    print(s.round(2).to_string())


if __name__ == "__main__":
    main()
