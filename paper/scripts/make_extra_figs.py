"""Extra report figures built only from results/*.csv (no new experiments)."""
import re, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figs"
COLORS = {"trunc": "#257de0", "cos": "#f47230", "summ": "#00b894", "lr_mmr": "#6a4ce2", "all": "#333333"}
NAMES = {"trunc": "Truncation", "cos": "Cosine", "summ": "Summarization", "lr_mmr": "Logistic+MMR"}
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#999999",
                     "legend.frameon": False, "font.family": "serif"})
W = 3.2
B4 = [100, 175, 250, 500]

def save(fig, name):
    fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=0.02); plt.close(fig)

def ci(s):
    m = re.match(r"([+-]?[\d.]+) \[([+-]?[\d.]+), ([+-]?[\d.]+)\]", s); return [float(x) for x in m.groups()]

# 1. evidence gain kept, by question type
bt = pd.read_csv(f"{R}/table_by_type.csv")
closed = {"bridge": 35.85, "comparison": 67.07}
fig, axes = plt.subplots(1, 2, figsize=(W, 2.05), sharey=True)
for ax, t in zip(axes, ["bridge", "comparison"]):
    full = bt[(bt.method == "all") & (bt.type == t)].f1.iloc[0]
    for m in NAMES:
        g = bt[(bt.method == m) & (bt.type == t) & bt.budget.isin([100, 175, 250, 500, 1000])].sort_values("budget")
        ax.plot(g.budget, 100 * (g.f1 - closed[t]) / (full - closed[t]), marker="o", ms=3, lw=1.4, color=COLORS[m], label=NAMES[m])
    ax.set_xscale("log"); ax.set_xticks([100, 250, 500, 1000]); ax.set_xticklabels(["100", "250", "500", "1k"])
    ax.minorticks_off(); ax.set_title(f"{t.capitalize()} (gain {full - closed[t]:.0f} F1)", fontsize=7)
    ax.set_xlabel("Budget (tokens)"); ax.axhline(100, color="#666", ls=":", lw=0.8)
axes[0].set_ylabel("Evidence gain kept (%)")
h, lb = axes[0].get_legend_handles_labels()
fig.legend(h, lb, loc="upper center", ncol=4, fontsize=6.2, handlelength=1.2, columnspacing=0.8)
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9)); fig.savefig(f"{OUT}/f_gain_type.pdf"); plt.close(fig)

# 2. where gold facts are lost
ls = pd.read_csv(f"{R}/table_loss_extraction_vs_selection.csv")
fig, ax = plt.subplots(figsize=(W, 2.3))
x = np.arange(len(B4)); w = 0.36
for k, m in enumerate(["lr_mmr", "summ"]):
    g = ls[(ls.method == m) & ls.budget.isin(B4)].set_index("budget").loc[B4]
    xs = x + (k - 0.5) * w
    ax.bar(xs, g["retained_%"], w * 0.92, color=COLORS[m], label=f"{NAMES[m]}: kept")
    ax.bar(xs, g["lost_at_selection_%"], w * 0.92, bottom=g["retained_%"], color=COLORS[m], alpha=0.3,
           label=f"{NAMES[m]}: lost in compression")
    ax.bar(xs, g["lost_at_extraction_%"], w * 0.92, bottom=g["retained_%"] + g["lost_at_selection_%"], color="#bbbbbb",
           label="Lost by reader extraction" if k == 0 else None)
ax.set_xticks(x); ax.set_xticklabels([str(b) for b in B4]); ax.set_xlabel("Budget (tokens)")
ax.set_ylabel("Gold supporting facts (%)"); ax.set_ylim(0, 100); ax.grid(axis="x", visible=False)
ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, handlelength=1.2, columnspacing=0.8)
save(fig, "f_loss")

# 3. summary audit
a = pd.read_csv(f"{R}/table_audit_summary_judged.csv").set_index("budget").loc[B4 + [1000]]
s = pd.read_csv(f"{R}/table_audit_summary_judged_strict_thinking.csv").set_index("budget").loc[B4 + [1000]]
fig, ax = plt.subplots(figsize=(W, 1.65))
bb = a.index.values
ax.plot(bb, a.cited_full, marker="o", ms=3, lw=1.4, color="#888888", label="Cited ids")
ax.plot(bb, a.judged_full, marker="s", ms=3, lw=1.4, color=COLORS["summ"], label="Judge: question-relevant")
ax.plot(bb, s.judged_full, marker="^", ms=3, lw=1.4, ls="--", color=COLORS["summ"], label="Judge: strict (all content)")
ax.set_xscale("log"); ax.set_xticks([100, 175, 250, 500, 1000]); ax.set_xticklabels(["100", "175", "250", "500", "1k"]); ax.minorticks_off()
ax.set_xlabel("Budget (tokens)"); ax.set_ylabel("Full support kept (%)"); ax.set_ylim(0, 85)
ax.legend(fontsize=6.5, loc="lower right")
save(fig, "f_audit")

# 4. failure rate by missing evidence
f = pd.read_csv(f"{R}/table_rq4_failure_by_missing.csv")
lab = {"all support kept": "nothing missing", "bridge: answer doc incomplete": "answer doc (2nd hop)",
       "bridge: bridge-entity doc incomplete": "bridge-entity doc (1st hop)", "both gold docs incomplete": "both gold docs",
       "one comparison entity incomplete": "one entity", "bridge: one doc incomplete (hop unknown)": None}
f["lab"] = f.missing_cat.map(lab); f = f.dropna(subset=["lab"])
order = [("bridge", "nothing missing"), ("bridge", "bridge-entity doc (1st hop)"), ("bridge", "answer doc (2nd hop)"),
         ("bridge", "both gold docs"), ("comparison", "nothing missing"), ("comparison", "one entity"), ("comparison", "both gold docs")]
rows = [f[(f.type == t) & (f.lab == l)].iloc[0] for t, l in order]
fig, ax = plt.subplots(figsize=(W, 1.85))
y = np.arange(len(rows))[::-1]
cols = ["#6a4ce2" if r.type == "bridge" else "#f47230" for r in rows]
ax.barh(y, [r.new_failure_rate for r in rows], color=cols, height=0.62)
for yi, r in zip(y, rows):
    ax.text(r.new_failure_rate + 0.6, yi, f"{r.new_failure_rate:.1f}% ({int(r.n):,})", va="center", fontsize=6.3)
ax.set_yticks(y); ax.set_yticklabels([("B: " if t == "bridge" else "C: ") + l for t, l in order])
ax.set_xlabel("Failure rate (%), number of cases in parentheses"); ax.set_xlim(0, 50); ax.grid(axis="y", visible=False)
save(fig, "f_fail")

# 5. MMR lambda sensitivity
l = pd.read_csv(f"{R}/table_lambda_sensitivity.csv")
fig, ax = plt.subplots(figsize=(W, 1.6))
for B, c in zip([175, 250, 500], ["#9a86ee", "#6a4ce2", "#3b2a8a"]):
    g = l[l.budget == B]
    ax.plot(g["lambda"], g["dev_full_support_%"], marker="o", ms=2.5, lw=1.3, color=c, label=f"B = {B}")
ax.set_xlabel(r"MMR redundancy weight $\lambda$"); ax.set_ylabel("Full support (%)")
ax.legend(fontsize=6.5, ncol=3, loc="center right", bbox_to_anchor=(1, 0.42))
save(fig, "f_lambda")

# 6. forced split vs co-located
d = pd.read_csv(f"{R}/table_forced_diff.csv")
fig, ax = plt.subplots(figsize=(W, 1.6))
for k, m in enumerate(["trunc", "cos", "lr_mmr"]):
    g = d[(d.method == m) & d.budget.isin([100, 175, 250, 500, 1000])].sort_values("budget")
    v = np.array([ci(s) for s in g["F1 split-coloc"]])
    xs = g.budget.values * (1 + 0.05 * (k - 1))
    ax.errorbar(xs, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], marker="o", ms=3, lw=1.3, capsize=1.5,
                color=COLORS[m], label=NAMES[m])
ax.axhline(0, color="#666", lw=0.8)
ax.set_xscale("log"); ax.set_xticks([100, 175, 250, 500, 1000]); ax.set_xticklabels(["100", "175", "250", "500", "1k"]); ax.minorticks_off()
ax.set_xlabel("Budget (tokens)"); ax.set_ylabel(r"$\Delta$F1 split $-$ co-located")
ax.legend(fontsize=6.5, loc="upper right")
save(fig, "f_split")
print("ok")
