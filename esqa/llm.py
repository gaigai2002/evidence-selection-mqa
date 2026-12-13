"""Thin, cached, thread-safe DeepSeek (OpenAI-compatible) chat client.

Every request is keyed by a hash of (model, messages, decoding params). Responses and the
API-reported token usage are appended to a JSONL cache so reruns are free and exact.
The API key is read from $DEEPSEEK_API_KEY or ~/.deepseek_key and never written anywhere.
"""
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .common import LLM_MODEL, WORK

CACHE_PATH = os.path.join(WORK, "llm_cache.jsonl")
_lock = threading.Lock()
_cache = None
_client = None


def _key():
    k = os.environ.get("DEEPSEEK_API_KEY")
    if not k:
        with open(os.path.expanduser("~/.deepseek_key")) as f:
            k = f.read().strip()
    return k


def client():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI(api_key=_key(), base_url="https://api.deepseek.com", timeout=120, max_retries=6)
    return _client


def _load():
    global _cache
    if _cache is None:
        _cache = {}
        if not os.path.exists(CACHE_PATH) and os.path.exists(CACHE_PATH + ".gz"):
            import gzip, shutil  # shipped compressed in the repository
            with gzip.open(CACHE_PATH + ".gz", "rb") as src, open(CACHE_PATH, "wb") as dst:
                shutil.copyfileobj(src, dst)
        if os.path.exists(CACHE_PATH):
            with open(CACHE_PATH) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        _cache[r["key"]] = r
                    except json.JSONDecodeError:
                        pass
    return _cache


def req_key(messages, max_tokens, json_mode, model):
    blob = json.dumps({"m": model, "msgs": messages, "mt": max_tokens, "json": json_mode, "t": 0}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def chat(messages, max_tokens=512, json_mode=False, model=LLM_MODEL, tag=""):
    cache = _load()
    k = req_key(messages, max_tokens, json_mode, model)
    if k in cache:
        return cache[k]
    api_model, _, variant = model.partition(":")  # "deepseek-v4-pro:nothink" = thinking mode disabled
    kw = dict(model=api_model, messages=messages, temperature=0, max_tokens=max_tokens)
    if variant == "nothink":
        kw["extra_body"] = {"thinking": {"type": "disabled"}}
    if json_mode:
        kw["response_format"] = {"type": "json_object"}
    for attempt in range(8):
        try:
            t0 = time.time()
            r = client().chat.completions.create(**kw)
            u = r.usage
            rec = {"key": k, "tag": tag, "text": r.choices[0].message.content or "",
                   "finish": r.choices[0].finish_reason, "served_model": r.model,
                   "prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens,
                   "cache_hit_tokens": getattr(u, "prompt_cache_hit_tokens", 0) or 0,
                   "latency": round(time.time() - t0, 3)}
            break
        except Exception as e:  # network hiccups / 5xx / rate limits
            if attempt == 7:
                raise
            time.sleep(2 ** attempt)
    with _lock:
        cache[k] = rec
        with open(CACHE_PATH, "a") as f:
            f.write(json.dumps(rec) + "\n")
    return rec


def chat_many(jobs, workers=64, desc=""):
    """jobs: list of dicts with kwargs for chat(). Returns results in order."""
    keys = [req_key(j["messages"], j.get("max_tokens", 512), j.get("json_mode", False), j.get("model", LLM_MODEL))
            for j in jobs]
    uniq = {}
    for k, j in zip(keys, jobs):
        uniq.setdefault(k, j)  # identical requests are sent once (deterministic decoding)
    res = {}
    done = 0
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(chat, **j): k for k, j in uniq.items()}
        for fut in futs:
            res[futs[fut]] = fut.result()
            done += 1
            if done % 1000 == 0:
                print(f"  [{desc}] {done}/{len(uniq)} unique ({time.time()-t0:.0f}s)", flush=True)
    return [res[k] for k in keys]
