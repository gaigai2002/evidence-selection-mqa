# Evidence Selection for Efficient Multi-Agent Question Answering

Course project (Zelin Gai, Old Dominion University). Two LLM reader agents each see half of a
HotpotQA (distractor) context and must fit their evidence into half of a fixed token budget before an
answering agent responds. We compare truncation, cosine selection, question-focused summarization and
a learned relevance scorer + MMR at budgets from 100 to 2,000 tokens.

* **Report (PDF):** [`paper/report.pdf`](paper/report.pdf) (LaTeX source in `paper/`)
* **Tables:** `results/*.csv`; **figures:** `results/figures/`
* **Dataset:** HotpotQA is public: <https://hotpotqa.github.io/>, or the Hugging Face mirror
  <https://huggingface.co/datasets/hotpotqa/hotpot_qa> (`distractor/` parquet files). The 1,000 sampled
  development question ids and the tuning/training ids are in `work/splits.json`.

Headline results (1,000 dev questions x 3 partition seeds, DeepSeek-V4.1-Flash for all agents):
closed-book 42.6 F1, all evidence 77.7 F1. At 100 tokens, summarization keeps 97% of the evidence gain
(76.7 F1) versus 33-48% for extractive selectors, but costs 1.4-1.6x more per question. The learned
scorer + MMR is not reliably better than cosine once an LLM reader has filtered the evidence.

## Layout
```
esqa/common.py    config (budgets, seeds), data loading, seeded partitions, tokenizer, message format, EM/F1
esqa/llm.py       cached, thread-safe DeepSeek client (OpenAI-compatible); cache = work/llm_cache.jsonl
esqa/agents.py    reader / summarizer / answerer prompts and parsers (fixed across methods)
esqa/select.py    bge-small embeddings, features, budget packing, selectors (trunc, cos, lr, lr_mmr, cos_mmr)
esqa/store.py     lookup of precomputed embeddings + scorer probabilities
scripts/01_train_scorer.py      embed train/tune/dev sentences, fit logistic scorer (train labels only)
scripts/02_readers.py           run both readers per (question, partition); cached extraction
scripts/03_tune.py              tune MMR lambda per budget on held-out training questions
scripts/04_run.py               all methods x budgets x seeds + forced split/co-located diagnostic
scripts/05_analyze.py           metrics, paired bootstrap CIs, RQ tables, error analysis, figures
scripts/06_audit_summaries.py   LLM-judge audit of all seed-0 summaries (deepseek-v4-pro) + judge calibration
scripts/07_pool_diagnostic.py   LLM-free selection from full reader pools (supplementary)
scripts/08_baselines.py         closed-book (no evidence) control
```

## Reproduce
```bash
pip install -r requirements.txt
# HotpotQA distractor parquet files from huggingface.co/datasets/hotpotqa/hotpot_qa (distractor/)
export ESQA_DATA=/path/to/parquet_dir   # default: ./data
export DEEPSEEK_API_KEY=...          # or put it in ~/.deepseek_key (never commit it)
python scripts/01_train_scorer.py     # ~40 min on 4 CPU cores (embedding); minutes on a GPU
python scripts/02_readers.py
python scripts/03_tune.py
python scripts/04_run.py
python scripts/08_baselines.py      # closed-book control (run before 05)
python scripts/05_analyze.py
python scripts/06_audit_summaries.py
python scripts/07_pool_diagnostic.py
```
With the shipped `work/llm_cache.jsonl.gz` (decompressed automatically on first use), steps 02/04/06 make no API calls and reproduce the exact
outputs (decoding is temperature 0 and every request is cached by hash). The embedding files
(`work/emb_*.npz`) are not shipped because of their size. Step 01 regenerates them.

All API usage: 100.5k unique LLM calls, 40.1M input and 9.5M output
tokens, about US$41.5 at peak list prices. Roughly $23 of this is the strict-criterion audit with
deepseek-v4-pro in thinking mode.


## License
MIT (code). HotpotQA is distributed under CC BY-SA 4.0 by its authors.
