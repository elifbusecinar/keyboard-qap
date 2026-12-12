"""Turkish text corpus: download (once, cached) and n-gram statistics.

The corpus is a set of random Turkish Wikipedia articles. The list of titles
and the article texts are cached in data/ so every later run is reproducible
without network access.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CORPUS_FILE = DATA / "trwiki_articles.jsonl"

API = "https://tr.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "keyboard-qap-course-project/1.0 (educational)"}

# 29 Turkish letters + q, w, x (used in loanwords) + two punctuation marks = 34 symbols.
ALPHABET = list("abcçdefgğhıijklmnoöprsştuüvyzqwx") + [".", ","]
SYMBOL_INDEX = {s: i for i, s in enumerate(ALPHABET)}


def tr_upper(text: str) -> str:
    """Turkish-aware upper-casing (i -> İ, ı -> I)."""
    return text.replace("i", "İ").replace("ı", "I").upper()


def tr_lower(text: str) -> str:
    """Turkish-aware lower-casing (I -> ı, İ -> i)."""
    return text.replace("I", "ı").replace("İ", "i").lower()


CATEGORIES = ("Kategori:Seçkin maddeler", "Kategori:Kaliteli maddeler")


def _get(s, params, tries=6):
    import requests
    for attempt in range(tries):
        try:
            r = s.get(API, params={**params, "format": "json"}, timeout=60)
            return r.json()
        except (ValueError, requests.exceptions.RequestException):
            # throttled (HTML error page) or connection reset: back off and retry
            time.sleep(30.0 * (attempt + 1))
    raise RuntimeError("Wikipedia API keeps refusing requests; try again later")


def fetch_corpus(n_articles: int = 120, seed: int = 2026, pause: float = 1.5) -> list[dict]:
    """Download long trwiki articles (featured + good articles), once.

    The article titles are listed from the two quality categories, a seeded
    random sample is drawn, and each article's plain text is stored in
    data/trwiki_articles.jsonl. Later runs read only this cache.
    """
    if CORPUS_FILE.exists():
        return load_corpus()
    import requests  # imported lazily: not needed once the cache exists

    DATA.mkdir(exist_ok=True)
    s = requests.Session()
    s.headers.update(HEADERS)
    titles: list[str] = []
    for cat in CATEGORIES:
        cont: dict = {}
        while True:
            js = _get(s, {"action": "query", "list": "categorymembers", "cmtitle": cat,
                          "cmnamespace": 0, "cmlimit": 500, **cont})
            titles += [m["title"] for m in js["query"]["categorymembers"]]
            if "continue" not in js:
                break
            cont = js["continue"]
            time.sleep(pause)
    titles = sorted(set(titles))
    print(f"  {len(titles)} candidate articles")
    random.Random(seed).shuffle(titles)
    partial = DATA / "partial.jsonl"
    done = {json.loads(l)["title"] for l in partial.open(encoding="utf-8")} if partial.exists() else set()
    with partial.open("a", encoding="utf-8") as f:
        for t in titles[:n_articles]:
            if t in done:
                continue
            js = _get(s, {"action": "query", "prop": "extracts", "explaintext": 1,
                          "titles": t, "redirects": 1})
            page = next(iter(js["query"]["pages"].values()))
            f.write(json.dumps({"title": t, "text": page.get("extract", "") or ""}, ensure_ascii=False) + "\n")
            f.flush()
            time.sleep(pause)
    partial.rename(CORPUS_FILE)
    return load_corpus()


def load_corpus() -> list[dict]:
    with CORPUS_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def ngram_counts(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Unigram vector u (n,) and directed bigram matrix B (n,n) over ALPHABET.

    A bigram is counted only between two consecutive characters that are both
    in the alphabet (a space or digit breaks the chain: the thumb press in
    between resets the hand).
    """
    n = len(ALPHABET)
    u = np.zeros(n)
    B = np.zeros((n, n))
    for text in texts:
        prev = None
        for ch in tr_lower(text):
            idx = SYMBOL_INDEX.get(ch)
            if idx is None:
                prev = None
                continue
            u[idx] += 1
            if prev is not None:
                B[prev, idx] += 1
            prev = idx
    return u, B


if __name__ == "__main__":
    arts = fetch_corpus()
    u, B = ngram_counts([a["text"] for a in arts])
    print(f"{len(arts)} articles, {int(u.sum())} symbols, {int(B.sum())} bigrams")
    order = np.argsort(-u)
    print(" ".join(f"{ALPHABET[i]}:{u[i] / u.sum():.3f}" for i in order))
