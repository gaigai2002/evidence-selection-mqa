"""Prompts and parsing for the three LLM roles: reader, summarizer, answering agent.
Prompts and decoding (temperature 0) are fixed across all selection methods."""
import json
import re

from .common import header, ntok, record_line
from .llm import chat_many

# ----------------------------------------------------------------------------- reader
READER_SYS = (
    "You are a reader agent in a two-reader question-answering system. You see only some of the "
    "documents; another reader sees the rest, and a separate answering agent will see only the "
    "sentences you extract. Extract every sentence from YOUR documents that could help answer the "
    "question, including facts about intermediate (bridge) entities and attribute values needed "
    "for comparisons, even if the question cannot be answered from your documents alone. Prefer "
    "recall: include a sentence when in doubt. Do not extract sentences that are clearly unrelated."
)


def reader_prompt(question, paras):
    """paras: list of (title, sentences) for this reader, in source order."""
    docs = []
    for t, sents in paras:
        lines = [f"Document: {t}"] + [f"  #{i}: {s.strip()}" for i, s in enumerate(sents)]
        docs.append("\n".join(lines))
    user = (f"Question: {question}\n\n" + "\n\n".join(docs) +
            '\n\nReturn JSON only: {"evidence": [{"title": "<document title>", "sid": <sentence number>}, ...]} '
            "listing the useful sentences (empty list if none).")
    return [{"role": "system", "content": READER_SYS}, {"role": "user", "content": user}]


def parse_reader(text, paras):
    """Map returned (title, sid) pairs back to verbatim sentences; drop invalid ids; source order."""
    valid = {t: s for t, s in paras}
    order = {t: k for k, (t, _) in enumerate(paras)}
    try:
        obj = json.loads(text)
        items = obj.get("evidence", []) if isinstance(obj, dict) else []
    except json.JSONDecodeError:
        items = []
    recs, n_invalid = set(), 0
    for it in items:
        try:
            t, i = str(it["title"]), int(it["sid"])
        except (KeyError, TypeError, ValueError):
            n_invalid += 1
            continue
        if t in valid and 0 <= i < len(valid[t]):
            recs.add((t, i))
        else:
            n_invalid += 1
    recs = sorted(recs, key=lambda x: (order[x[0]], x[1]))
    return [(t, i, valid[t][i].strip()) for t, i in recs], n_invalid


# ----------------------------------------------------------------------------- summarizer
SUMM_SYS = (
    "You compress evidence for an answering agent that cannot see the source documents. Write a "
    "question-focused summary of the evidence that keeps every fact needed to answer the question, "
    "including intermediate entities, relations, names, dates and numbers needed for comparisons. "
    "After each claim, cite its source sentence id(s) in the form [Title #n]. Do not answer the "
    "question and do not add facts that are not in the evidence."
)


def summ_prompt(question, records, limit_tokens):
    ev = "\n".join(record_line(*r) for r in records)
    approx_words = max(20, int(limit_tokens * 0.6))
    user = (f"Question: {question}\n\nEvidence:\n{ev}\n\nWrite the summary in at most {limit_tokens} tokens "
            f"(about {approx_words} words), citations included. Output only the summary.")
    return [{"role": "system", "content": SUMM_SYS}, {"role": "user", "content": user}]


def enforce_limit(reader, summary, limit):
    """Serialized summary message, hard-truncated (token level) to the per-reader limit."""
    from .common import tokenizer
    msg = header(reader) + "\n" + summary.strip()
    if ntok(msg) <= limit:
        return msg, False
    tk = tokenizer()
    ids = tk.encode(msg, add_special_tokens=False).ids[:limit]
    msg = tk.decode(ids)
    while ntok(msg) > limit:  # decode/encode round trip can drift by a token
        ids = ids[:-1]
        msg = tk.decode(ids)
    return msg, True


CITE_RE = re.compile(r"\[([^\[\]#]+?)\s*#\s*(\d+)\]")


def cited_ids(text):
    out = set()
    for m in CITE_RE.finditer(text):
        for part in [m.group(0)]:
            out.add((m.group(1).strip(), int(m.group(2))))
    # also accept "[Title #1, #2]" style lists
    for m in re.finditer(r"\[([^\[\]#]+?)\s*#\s*(\d+(?:\s*,\s*#?\s*\d+)+)\]", text):
        for n in re.findall(r"\d+", m.group(2)):
            out.add((m.group(1).strip(), int(n)))
    return out


# ----------------------------------------------------------------------------- answerer
ANS_SYS = (
    "You are the answering agent in a multi-agent question-answering system. You cannot see any "
    "documents; you only receive evidence messages from two reader agents. Answer the question using "
    "the evidence. If the evidence is incomplete, give your best guess. Give the shortest possible "
    "answer: an entity name, date, number or short phrase, or exactly 'yes' or 'no' for yes/no questions."
)


def answer_prompt(question, msg_a, msg_b):
    user = (f"Question: {question}\n\n{msg_a}\n\n{msg_b}\n\n"
            'Return JSON only: {"answer": "<short answer>"}')
    return [{"role": "system", "content": ANS_SYS}, {"role": "user", "content": user}]


def parse_answer(text):
    try:
        obj = json.loads(text)
        a = obj.get("answer", "") if isinstance(obj, dict) else ""
        return str(a).strip()
    except json.JSONDecodeError:
        m = re.search(r'"answer"\s*:\s*"([^"]*)"', text)
        return m.group(1) if m else text.strip()
