"""Metrics, paired bootstrap CIs, RQ tables, error analysis and plots.
Writes CSV/Markdown tables and PNG figures to results/."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from esqa.common import BUDGETS, PROPOSAL_BUDGETS, ROOT, SEEDS, WORK, dev_sample, normalize_answer  # noqa: E402

OUT = os.path.join(ROOT, "results")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
RNG = np.random.default_rng(0)
NBOOT = 10000

NAMES = {"all": "All evidence (uncapped)", "trunc": "Truncation (source-order prefix)", "cos": "Cosine similarity",
         "summ": "Summarization", "lr_mmr": "Logistic relevance + MMR", "lr": "Ablation: logistic, no MMR",
         "cos_mmr": "Ablation: cosine + MMR (no learned scorer)"}
MAIN = ["trunc", "cos", "summ", "lr_mmr"]
ABL = ["lr_mmr", "lr", "cos_mmr"]
COLORS = {"trunc": "#257de0", "cos": "#f47230", "summ": "#00b894", "lr_mmr": "#6a4ce2", "lr": "#ee7fac",
          "cos_mmr": "#008a17", "all": "#666666"}
METRICS = ["em", "f1", "sf_recall", "full_support"]


def load(settings):
    return pd.concat([pd.read_parquet(os.path.join(WORK, f"results_{s}.parquet")) for s in settings], ignore_index=True)


def per_question(df, cols):
    """Average over seeds within question -> one row per (qid, method, budget)."""
    return df.groupby(["qid", "type", "method", "budget"], as_index=False)[cols].mean()


def boot_ci(x):
    x = np.asarray(x, float)
    n = len(x)
    idx = RNG.integers(0, n, size=(NBOOT, n))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(pq, m1, b1, m2, b2, col, mask=None):
    a = pq[(pq.method == m1) & (pq.budget == b1)].set_index("qid")[col]
    b = pq[(pq.method == m2) & (pq.budget == b2)].set_index("qid")[col]
    common = a.index.intersection(b.index)
    if mask is not None:
        common = common.intersection(mask)
    d = (a.loc[common] - b.loc[common]).values * (100 if col in METRICS else 1)
    return boot_ci(d)


def fmt(ci, nd=1):
    return f"{ci[0]:+.{nd}f} [{ci[1]:+.{nd}f}, {ci[2]:+.{nd}f}]"


# DeepSeek deepseek-flash list prices, US$ per 1M tokens (api-docs.deepseek.com, Dec 2026), peak hours
PRICE_IN_MISS, PRICE_IN_HIT, PRICE_OUT = 0.30, 0.006, 1.20  # off-peak is exactly half


def add_cost(df):
    tin = df.reader_in + df.summ_in + df.ans_in
    tout = df.reader_out + df.summ_out + df.ans_out
    hit = df.reader_hit + df.summ_hit + df.ans_hit
    df["cost_in_usd"] = tin * PRICE_IN_MISS / 1e6               # no prompt caching (deterministic upper bound)
    df["cost_out_usd"] = tout * PRICE_OUT / 1e6
    df["cost_usd"] = df.cost_in_usd + df.cost_out_usd
    df["cost_cached_usd"] = ((tin - hit) * PRICE_IN_MISS + hit * PRICE_IN_HIT + tout * PRICE_OUT) / 1e6
    return df


def closed_book():
    path = os.path.join(WORK, "baselines_hotpot_chat.parquet")
    return pd.read_parquet(path) if os.path.exists(path) else None


def main():
    df = add_cost(load([f"dev_s{s}" for s in SEEDS]))
    cols = METRICS + ["tx_tokens", "total_tokens", "reader_in", "reader_out", "summ_in", "summ_out", "ans_in",
                      "ans_out", "extract_recall", "extract_full", "summ_overflow", "summ_rewrites",
                      "cost_usd", "cost_in_usd", "cost_out_usd", "cost_cached_usd"]
    pq = per_question(df, cols)
    report = {}

    # ---------------------------------------------------------------- Table 1: main results
    rows = []
    for (m, b), g in pq.groupby(["method", "budget"]):
        r = {"method": m, "budget": b, "n_q": len(g)}
        for c in METRICS:
            r[c] = 100 * g[c].mean()
        for c in ["tx_tokens", "total_tokens", "reader_in", "reader_out", "summ_in", "summ_out", "ans_in", "ans_out"]:
            r[c] = g[c].mean()
        r["summ_overflow_rate"] = g["summ_overflow"].mean() / 2
        r["summ_rewrites_per_reader"] = g["summ_rewrites"].mean() / 2
        for c in ["cost_usd", "cost_in_usd", "cost_out_usd", "cost_cached_usd"]:
            r[c + "_per_1k_q"] = 1000 * g[c].mean()
        if m != "all":
            r["dF1_vs_all"] = fmt(paired(pq, m, b, "all", 0, "f1"))
            r["dEM_vs_all"] = fmt(paired(pq, m, b, "all", 0, "em"))
            r["dFull_vs_all"] = fmt(paired(pq, m, b, "all", 0, "full_support"))
        rows.append(r)
    t1 = pd.DataFrame(rows)
    cb = closed_book()
    if cb is not None:
        cbf1, cbem = 100 * cb.f1.mean(), 100 * cb.em.mean()
        allf1, allem = t1[t1.method == "all"].f1.iloc[0], t1[t1.method == "all"].em.iloc[0]
        t1["evidence_gain_F1"] = t1.f1 - cbf1
        t1["evidence_gain_retained_%"] = 100 * (t1.f1 - cbf1) / (allf1 - cbf1)
        cbrow = {"method": "closed_book", "budget": 0, "n_q": len(cb), "em": cbem, "f1": cbf1, "sf_recall": 0.0,
                 "full_support": 0.0, "tx_tokens": 0.0, "ans_in": cb.ans_in.mean(), "ans_out": cb.ans_out.mean(),
                 "evidence_gain_F1": 0.0, "evidence_gain_retained_%": 0.0}
        t1 = pd.concat([t1, pd.DataFrame([cbrow])], ignore_index=True)
        report["closed_book"] = {"f1": cbf1, "em": cbem,
                                 "f1_by_type": (100 * cb.groupby("type").f1.mean()).to_dict(),
                                 "em_by_type": (100 * cb.groupby("type").em.mean()).to_dict()}
        cbq = cb.set_index("qid")
        pq = pq.merge(cbq[["f1"]].rename(columns={"f1": "cb_f1"}), left_on="qid", right_index=True, how="left")
    t1["order"] = t1.method.map({k: i for i, k in enumerate(["closed_book", "all"] + MAIN + ["lr", "cos_mmr"])})
    t1 = t1.sort_values(["order", "budget"]).drop(columns="order")
    t1.to_csv(os.path.join(OUT, "table_main.csv"), index=False)

    # ---------------------------------------------------------------- where does the budget bind?
    allr_ = df[df.method == "all"]
    bind = []
    for b in BUDGETS:
        binds = (allr_.tx_A > b // 2) | (allr_.tx_B > b // 2)
        bind.append({"budget": b, "runs_where_budget_binds_%": 100 * binds.mean()})
    bind = pd.DataFrame(bind)
    bind.to_csv(os.path.join(OUT, "table_budget_binding.csv"), index=False)
    report["budget_binding"] = bind.to_dict("records")

    # ---------------------------------------------------------------- MMR lambda sensitivity
    lambda_curve()

    # ---------------------------------------------------------------- seed-level spread (robustness)
    seed_tab = df.groupby(["setting", "method", "budget"])["f1"].mean().unstack(0) * 100
    seed_tab.round(2).to_csv(os.path.join(OUT, "table_f1_by_seed.csv"))

    # ---------------------------------------------------------------- by question type
    rows = []
    for (m, b, ty), g in pq.groupby(["method", "budget", "type"]):
        r = {"method": m, "budget": b, "type": ty, "n_q": len(g)}
        for c in METRICS:
            r[c] = 100 * g[c].mean()
        r["tx_tokens"] = g.tx_tokens.mean()
        if m != "all":
            mask = pd.Index(g.qid)
            r["dF1_vs_all"] = fmt(paired(pq, m, b, "all", 0, "f1", mask))
        rows.append(r)
    t2 = pd.DataFrame(rows)
    t2.to_csv(os.path.join(OUT, "table_by_type.csv"), index=False)

    # ---------------------------------------------------------------- RQ2 thresholds
    rq2 = []
    for ty in ["all types", "bridge", "comparison"]:
        mask = pd.Index(pq.qid.unique()) if ty == "all types" else pd.Index(pq[pq.type == ty].qid.unique())
        for m in MAIN + ["lr", "cos_mmr"]:
            point, strict = None, None
            for b in sorted(BUDGETS):
                ci = paired(pq, m, b, "all", 0, "f1", mask)
                if point is None and ci[0] >= -1:
                    point = b
                if strict is None and ci[1] >= -1:
                    strict = b
            rq2.append({"subset": ty, "method": m, "smallest_budget_point_within_1F1": point,
                        "smallest_budget_CI_lower_within_1F1": strict,
                        "smallest_proposal_budget_point": next((b for b in PROPOSAL_BUDGETS if paired(pq, m, b, "all", 0, "f1", mask)[0] >= -1), None)})
    rq2 = pd.DataFrame(rq2)
    rq2.to_csv(os.path.join(OUT, "table_rq2_thresholds.csv"), index=False)

    # ---------------------------------------------------------------- RQ3 ablations
    rq3 = []
    for b in BUDGETS:
        for other, label in [("lr", "remove redundancy penalty (MMR)"), ("cos_mmr", "remove learned relevance")]:
            rq3.append({"budget": b, "ablation": label,
                        "dF1 (full - ablated)": fmt(paired(pq, "lr_mmr", b, other, b, "f1")),
                        "dEM": fmt(paired(pq, "lr_mmr", b, other, b, "em")),
                        "dFullSupport": fmt(paired(pq, "lr_mmr", b, other, b, "full_support")),
                        "dSFrecall": fmt(paired(pq, "lr_mmr", b, other, b, "sf_recall"))})
        rq3.append({"budget": b, "ablation": "learned+MMR vs cosine (both components)",
                    "dF1 (full - ablated)": fmt(paired(pq, "lr_mmr", b, "cos", b, "f1")),
                    "dEM": fmt(paired(pq, "lr_mmr", b, "cos", b, "em")),
                    "dFullSupport": fmt(paired(pq, "lr_mmr", b, "cos", b, "full_support")),
                    "dSFrecall": fmt(paired(pq, "lr_mmr", b, "cos", b, "sf_recall"))})
    rq3 = pd.DataFrame(rq3)
    rq3.to_csv(os.path.join(OUT, "table_rq3_ablations.csv"), index=False)

    # pairwise method comparisons at each budget (vs truncation and vs cosine)
    pw = []
    for b in BUDGETS:
        for m in ["cos", "summ", "lr_mmr"]:
            pw.append({"budget": b, "comparison": f"{m} - trunc", "dF1": fmt(paired(pq, m, b, "trunc", b, "f1")),
                       "dFull": fmt(paired(pq, m, b, "trunc", b, "full_support"))})
        for m in ["summ", "lr_mmr"]:
            pw.append({"budget": b, "comparison": f"{m} - cos", "dF1": fmt(paired(pq, m, b, "cos", b, "f1")),
                       "dFull": fmt(paired(pq, m, b, "cos", b, "full_support"))})
    pd.DataFrame(pw).to_csv(os.path.join(OUT, "table_pairwise.csv"), index=False)

    # ---------------------------------------------------------------- extraction vs selection loss
    ext = df[df.method != "all"].copy()
    ext["gold_lost_extraction"] = ext.n_gold - ext.gold_extracted
    ext["gold_lost_selection"] = ext.gold_extracted - ext.gold_kept
    loss = ext.groupby(["method", "budget"]).apply(lambda g: pd.Series({
        "gold_facts": g.n_gold.sum(), "lost_at_extraction_%": 100 * g.gold_lost_extraction.sum() / g.n_gold.sum(),
        "lost_at_selection_%": 100 * g.gold_lost_selection.sum() / g.n_gold.sum(),
        "retained_%": 100 * g.gold_kept.sum() / g.n_gold.sum()}), include_groups=False).reset_index()
    loss.to_csv(os.path.join(OUT, "table_loss_extraction_vs_selection.csv"), index=False)
    allrows = df[df.method == "all"]
    report["extraction"] = {"sf_recall": 100 * allrows.sf_recall.mean(), "full_support": 100 * allrows.full_support.mean(),
                            "records_tx_tokens": allrows.tx_tokens.mean(), "tx_tokens_p90": float(allrows.tx_tokens.quantile(.9)),
                            "tx_tokens_max": float(allrows.tx_tokens.max())}

    # ---------------------------------------------------------------- RQ4 error analysis
    rq4 = error_analysis(df)
    report["rq4"] = rq4

    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(report, f, indent=1, default=float)
    plots(pq, t1, t2)
    print(t1[["method", "budget", "em", "f1", "sf_recall", "full_support", "tx_tokens", "total_tokens", "dF1_vs_all"]].round(1).to_string())
    print(rq2.to_string())
    print(rq3.to_string())


def lambda_curve():
    """Supporting-fact retention as a function of the MMR penalty, on the training tuning set (from the
    tuning grid) and on the dev set (seed-0 reader candidates; no LLM calls needed)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from esqa.common import jload, valid_sf
    from esqa.select import select
    from esqa.store import Store
    tun = jload(os.path.join(WORK, "mmr_tuning.json"))
    lams = [g["lambda"] for g in tun["lr_mmr"]["250"]["grid"]]
    dev = {e["id"]: e for e in dev_sample()}
    rd = jload(os.path.join(WORK, "readers_dev_s0.json"))
    st = Store("dev")
    pre = {(q, r): ([tuple(x) for x in v["readers"][r]["records"]],) + st.get(q, [tuple(x) for x in v["readers"][r]["records"]])
           for q, v in rd.items() for r in "AB"}
    rows = []
    for B in [100, 175, 250, 500]:
        for lam in lams:
            full = []
            for q in rd:
                sf, got = set(valid_sf(dev[q])), set()
                for r in "AB":
                    recs, qv, E, p = pre[(q, r)]
                    got |= {(recs[i][0], recs[i][1]) for i in select("lr_mmr", r, recs, B // 2, qvec=qv, E=E, prob=p, lam=lam)}
                full.append(sf <= got)
            tg = next(g for g in tun["lr_mmr"][str(B)]["grid"] if g["lambda"] == lam)
            rows.append({"budget": B, "lambda": lam, "dev_full_support_%": 100 * np.mean(full),
                         "tune_full_support_%": 100 * tg["full"], "tuned_lambda": tun["lr_mmr"][str(B)]["lambda"]})
    lc = pd.DataFrame(rows)
    lc.to_csv(os.path.join(OUT, "table_lambda_sensitivity.csv"), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    cols = {100: "#257de0", 175: "#f47230", 250: "#00b894", 500: "#6a4ce2"}
    for ax, col, title in zip(axes, ["tune_full_support_%", "dev_full_support_%"],
                              ["Training tuning set (300 questions)", "Dev set, seed 0 (1,000 questions)"]):
        for B, g in lc.groupby("budget"):
            ax.plot(g["lambda"], g[col], marker="o", ms=4, lw=2, color=cols[B], label=f"budget {B}")
        ax.set_xlabel("MMR redundancy penalty λ")
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(True, color="#e6e6e6")
    axes[0].set_ylabel("Questions retaining all gold support (%)")
    axes[0].legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.33))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_lambda_sensitivity.png"), dpi=160)
    plt.close(fig)


def answer_doc(ex):
    """For bridge questions, the gold paragraph that contains the answer string (second hop)."""
    gold = sorted({t for t, _ in ex["sf"]})
    a = normalize_answer(ex["answer"])
    hits = [t for t, sents in ex["paragraphs"] if t in gold and a and a in normalize_answer(" ".join(sents))]
    return hits[0] if len(hits) == 1 else None


def error_analysis(df):
    dev = {e["id"]: e for e in dev_sample()}
    d = df[df.method.isin(["trunc", "cos", "summ", "lr_mmr", "lr", "cos_mmr"]) & df.budget.isin(BUDGETS)].copy()
    base = df[df.method == "all"].set_index(["setting", "qid"])[["f1", "em", "full_support"]]
    d = d.join(base, on=["setting", "qid"], rsuffix="_all")
    d["fail"] = (d.f1 < 0.5).astype(int)

    def cat(row):
        ex = dev[row.qid]
        miss = {m.rsplit("#", 1)[0] for m in row.missing}
        gold = sorted({t for t, _ in ex["sf"]})
        if len(row.missing) == 0:
            return "all support kept"
        if len(miss) == 2:
            return "both gold docs incomplete"
        if ex["type"] == "comparison":
            return "one comparison entity incomplete"
        ad = answer_doc(ex)
        if ad is None:
            return "bridge: one doc incomplete (hop unknown)"
        return "bridge: answer doc incomplete" if ad in miss else "bridge: bridge-entity doc incomplete"

    d["missing_cat"] = d.apply(cat, axis=1)
    out = {}
    # failure rate conditional on what was lost, among questions the uncapped baseline answered (F1>=0.5)
    ok = d[d.f1_all >= 0.5]
    tab = ok.groupby(["type", "missing_cat"]).agg(n=("fail", "size"), new_failure_rate=("fail", "mean")).reset_index()
    tab["new_failure_rate"] *= 100
    tab.to_csv(os.path.join(OUT, "table_rq4_failure_by_missing.csv"), index=False)
    # same split by natural support status (split vs co-located)
    tab2 = ok.assign(lost=lambda x: np.where(x.full_support < 1, "support lost", "support kept")).groupby(
        ["status", "type", "lost"]).agg(n=("fail", "size"), new_failure_rate=("fail", "mean")).reset_index()
    tab2["new_failure_rate"] *= 100
    tab2.to_csv(os.path.join(OUT, "table_rq4_status.csv"), index=False)
    # risk difference with bootstrap CI: P(fail | support lost) - P(fail | support kept), by status
    rd = []
    for st in ["split", "colocated"]:
        g = ok[ok.status == st]
        lost, kept = g[g.full_support < 1].fail.values, g[g.full_support >= 1].fail.values
        bs = [RNG.choice(lost, len(lost)).mean() - RNG.choice(kept, len(kept)).mean() for _ in range(2000)]
        rd.append({"status": st, "n_lost": len(lost), "n_kept": len(kept), "fail_if_lost_%": 100 * lost.mean(),
                   "fail_if_kept_%": 100 * kept.mean(), "risk_diff_pp": 100 * (lost.mean() - kept.mean()),
                   "ci_lo": 100 * np.percentile(bs, 2.5), "ci_hi": 100 * np.percentile(bs, 97.5)})
    pd.DataFrame(rd).to_csv(os.path.join(OUT, "table_rq4_riskdiff.csv"), index=False)
    out["risk_difference"] = rd
    # natural status shares and uncapped/extraction metrics by status
    allr = df[df.method == "all"]
    st = allr.groupby("status").agg(n=("qid", "size"), f1=("f1", "mean"), em=("em", "mean"),
                                    extract_full=("extract_full", "mean"), extract_recall=("extract_recall", "mean"))
    st.to_csv(os.path.join(OUT, "table_status_uncapped.csv"))
    out["status_uncapped"] = st.reset_index().to_dict("records")

    # forced diagnostic: same questions, support co-located vs split by construction
    try:
        fd = load(["dev_coloc", "dev_split"])
        pqf = fd.groupby(["setting", "method", "budget", "type"])[METRICS + ["tx_tokens", "extract_full"]].mean().reset_index()
        for c in METRICS + ["extract_full"]:
            pqf[c] *= 100
        pqf.to_csv(os.path.join(OUT, "table_forced_partition.csv"), index=False)
        # paired difference split - coloc for each method/budget
        rows = []
        for (m, b), _ in fd.groupby(["method", "budget"]):
            a = fd[(fd.setting == "dev_split") & (fd.method == m) & (fd.budget == b)].set_index("qid")
            c = fd[(fd.setting == "dev_coloc") & (fd.method == m) & (fd.budget == b)].set_index("qid")
            rows.append({"method": m, "budget": b, "F1 split-coloc": fmt(boot_ci(100 * (a.f1 - c.f1.loc[a.index]))),
                         "Full split-coloc": fmt(boot_ci(100 * (a.full_support - c.full_support.loc[a.index]))),
                         "ExtractFull split-coloc": fmt(boot_ci(100 * (a.extract_full - c.extract_full.loc[a.index])))})
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "table_forced_diff.csv"), index=False)
    except FileNotFoundError:
        pass

    # examples for the qualitative analysis
    ex_rows = ok[(ok.fail == 1) & (ok.budget.isin([250, 500]))].sample(frac=1, random_state=0)
    ex_rows = ex_rows.groupby("missing_cat").head(4)
    exs = []
    for _, r in ex_rows.iterrows():
        exs.append({"qid": r.qid, "type": r.type, "method": r.method, "budget": int(r.budget), "status": r.status,
                    "question": dev[r.qid]["question"], "gold": r.gold, "pred": r.pred, "missing": list(r.missing),
                    "category": r.missing_cat, "msg_A": r.msg_A, "msg_B": r.msg_B})
    with open(os.path.join(OUT, "error_examples.json"), "w") as f:
        json.dump(exs, f, indent=1)
    return out


def plots(pq, t1, t2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.edgecolor": "#999999"})
    allr = t1[t1.method == "all"].iloc[0]
    cbr = t1[t1.method == "closed_book"].iloc[0] if (t1.method == "closed_book").any() else None

    def nonbind(ax):
        ax.axvspan(750, 2600, color="#efefef", zorder=0, lw=0)
        ax.annotate("budget binds in\n<0.3% of runs", (0.985, 0.45), xycoords="axes fraction", ha="right", va="center",
                    fontsize=8, color="#666666")
        ax.set_xlim(85, 2400)

    def cbline(ax, col, val=None):
        v = val if val is not None else (cbr[col] if cbr is not None else None)
        if v is not None and col in ("f1", "em"):
            ax.axhline(v, color="#666666", ls=":", lw=1.2)
            ax.annotate("Closed book (no evidence)", (0.01, v), xycoords=("axes fraction", "data"), ha="left",
                        va="bottom", fontsize=8, color="#666666")

    def ref(ax, y, label=True):
        ax.axhline(y, color=COLORS["all"], ls="--", lw=1.2)
        if label:
            ax.annotate("All evidence (uncapped)", (1.0, y), xycoords=("axes fraction", "data"), ha="right", va="bottom",
                        fontsize=8, color="#666666")

    def ci_band(m, col, sub=None):
        lo, hi = [], []
        for b in BUDGETS:
            g = pq[(pq.method == m) & (pq.budget == b)]
            if sub is not None:
                g = g[g.type == sub]
            _, l, h = boot_ci(100 * g[col].values)
            lo.append(l)
            hi.append(h)
        return lo, hi

    # Fig 1: F1 / EM / full support vs budget
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, col, title in zip(axes, ["f1", "em", "full_support"],
                              ["Answer F1", "Exact match", "Questions retaining all gold support (%)"]):
        for m in MAIN:
            g = t1[t1.method == m]
            ax.plot(g.budget, g[col], marker="o", ms=5, lw=2, color=COLORS[m], label=NAMES[m])
            lo, hi = ci_band(m, col)
            ax.fill_between(BUDGETS, lo, hi, color=COLORS[m], alpha=0.12, lw=0)
        ref(ax, allr[col])
        cbline(ax, col)
        nonbind(ax)
        ax.set_xscale("log")
        ax.set_xticks(BUDGETS)
        ax.set_xticklabels(BUDGETS)
        ax.set_xlabel("Communication budget (tokens, both readers)")
        ax.set_title(title, loc="left", fontsize=11)
    jpath = os.path.join(OUT, "table_audit_summary_judged.csv")
    if os.path.exists(jpath):  # judged (meaning-level) support retention for summaries, seed 0
        j = pd.read_csv(jpath)
        h, = axes[2].plot(j.budget, j.judged_full, marker="s", ms=5, lw=2, ls="--", color=COLORS["summ"],
                          label="Summarization, judged meaning (seed 0)")
        axes[2].legend(handles=[h], frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0.02, 0.62))
    axes[0].legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 0.08))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_accuracy_vs_budget.png"), dpi=160)
    plt.close(fig)

    # Fig 2: F1 vs transmitted tokens and vs total inference tokens
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, col, xl in zip(axes, ["tx_tokens", "total_tokens"],
                           ["Mean transmitted tokens (reader messages)", "Mean total inference tokens per question (all LLM calls)"]):
        for m in MAIN:
            g = t1[t1.method == m]
            ax.plot(g[col], g.f1, marker="o", ms=5, lw=2, color=COLORS[m], label=NAMES[m])
        ax.plot([allr[col]], [allr.f1], marker="*", ms=12, color=COLORS["all"], ls="none", label=NAMES["all"])
        ax.set_xlabel(xl)
        ax.set_ylabel("Answer F1")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    axes[0].set_title("Accuracy vs communication", loc="left", fontsize=11)
    axes[1].set_title("Accuracy vs end-to-end token cost", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_accuracy_vs_tokens.png"), dpi=160)
    plt.close(fig)

    # Fig 3: by question type
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, ty in zip(axes, ["bridge", "comparison"]):
        for m in MAIN:
            g = t2[(t2.method == m) & (t2.type == ty)]
            ax.plot(g.budget, g.f1, marker="o", ms=5, lw=2, color=COLORS[m], label=NAMES[m])
            lo, hi = ci_band(m, "f1", ty)
            ax.fill_between(BUDGETS, lo, hi, color=COLORS[m], alpha=0.12, lw=0)
        ref(ax, t2[(t2.method == "all") & (t2.type == ty)].f1.iloc[0])
        cb = closed_book()
        if cb is not None:
            cbline(ax, "f1", 100 * cb[cb.type == ty].f1.mean())
        nonbind(ax)
        ax.set_xscale("log")
        ax.set_xticks(BUDGETS)
        ax.set_xticklabels(BUDGETS)
        ax.set_xlabel("Communication budget (tokens)")
        ax.set_title(f"{ty.capitalize()} questions: answer F1", loc="left", fontsize=11)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_by_type.png"), dpi=160)
    plt.close(fig)

    # Fig 4: ablations
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, col, title in zip(axes, ["f1", "full_support"], ["Answer F1", "Questions retaining all gold support (%)"]):
        for m in ABL:
            g = t1[t1.method == m]
            ax.plot(g.budget, g[col], marker="o", ms=5, lw=2, color=COLORS[m], label=NAMES[m])
        ref(ax, allr[col])
        nonbind(ax)
        ax.set_xscale("log")
        ax.set_xticks(BUDGETS)
        ax.set_xticklabels(BUDGETS)
        ax.set_xlabel("Communication budget (tokens)")
        ax.set_title(title, loc="left", fontsize=11)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_ablations.png"), dpi=160)
    plt.close(fig)

    # Fig 5: failure rate by what was lost
    tab = pd.read_csv(os.path.join(OUT, "table_rq4_failure_by_missing.csv"))
    tab = tab[tab.n >= 30]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    labels = [f"{r.type}: {r.missing_cat} (n={r.n})" for r in tab.itertuples()]
    ax.barh(range(len(tab)), tab.new_failure_rate, color="#257de0", height=0.6)
    ax.set_yticks(range(len(tab)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    for i, v in enumerate(tab.new_failure_rate):
        ax.text(v + 0.5, i, f"{v:.0f}%", va="center", fontsize=8, color="#191919")
    ax.set_xlabel("Failure rate (F1 < 0.5) among questions the uncapped baseline answered")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_failure_by_missing.png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
