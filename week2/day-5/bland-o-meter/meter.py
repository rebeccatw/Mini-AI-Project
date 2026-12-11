"""The measuring instrument: sample the AI 'average', embed, score blandness.

Key idea: N *independent* calls (fresh context each) reveal the model's real default answer -
what N different people typing the same request would get.
"""
from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from llm_client import LLMClient

CACHE_DIR = Path(__file__).parent / "output" / "cache"


def plain_prompt(brief: str) -> list[dict]:
    """What a normal user types into ChatGPT. No system prompt, no tricks."""
    return [{"role": "user", "content": f"{brief}\nReply with the answer only."}]


def _clean(text: str) -> str:
    return text.strip().strip('"“”').strip()


def _cache_path(client: LLMClient, brief: str, n: int) -> Path:
    key = hashlib.sha1(f"{client.model}|{brief}|{n}".encode()).hexdigest()[:10]
    return CACHE_DIR / f"baseline-{key}.json"


def is_cached(client: LLMClient, brief: str, n: int) -> bool:
    return _cache_path(client, brief, n).exists()


def sample_independent(client: LLMClient, brief: str, n: int, refresh: bool = False) -> list[str]:
    """n fresh-context calls. Cached per (model, brief, n) so the yardstick stays fixed."""
    cache = _cache_path(client, brief, n)
    if cache.exists() and not refresh:
        return json.loads(cache.read_text())["samples"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        samples = list(pool.map(lambda _: _clean(client.chat(plain_prompt(brief))), range(n)))

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"model": client.model, "brief": brief, "samples": samples}, indent=2))
    return samples


def embed(client: LLMClient, texts: list[str]) -> np.ndarray:
    v = np.array(client.embed(texts), dtype=float)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class Yardstick:
    """Fixed reference built from the independent AI samples."""

    def __init__(self, samples: list[str], vecs: np.ndarray):
        self.samples = samples
        self.vecs = vecs
        c = vecs.mean(axis=0)
        self.centroid = c / np.linalg.norm(c)
        # leave-one-out similarity of each AI sample to the centroid of the others
        n = len(vecs)
        total = vecs.sum(axis=0)
        loo = []
        for i in range(n):
            ci = (total - vecs[i]) / (n - 1)
            loo.append(float(vecs[i] @ (ci / np.linalg.norm(ci))))
        self.baseline_sims = np.array(loo)

    # Similarity to the AI average below which an answer counts as fully deviant (0).
    # Calibrated on text-embedding-3-small: off-topic text ~0.05, deviant on-brief ideas ~0.25-0.35.
    FLOOR = 0.20

    def score(self, vec: np.ndarray) -> dict:
        """Blandness 0-100: linear scale from FLOOR (0) to the median AI answer (100)."""
        sim = float(vec @ self.centroid)
        top = float(np.median(self.baseline_sims))
        blandness = round(100 * min(1.0, max(0.0, (sim - self.FLOOR) / (top - self.FLOOR))))
        twin_sims = self.vecs @ vec
        j = int(np.argmax(twin_sims))
        return {
            "blandness": blandness,
            "similarity_to_ai_average": round(sim, 3),
            "ai_twin": self.samples[j],
            "ai_twin_similarity": round(float(twin_sims[j]), 3),
        }

    def distinct_count(self) -> int:
        return distinct_count(self.samples)

    def most_typical(self, k: int = 5) -> list[str]:
        order = np.argsort(-(self.vecs @ self.centroid))
        seen, out = set(), []
        for i in order:
            s = self.samples[i]
            if _key(s) not in seen:
                seen.add(_key(s))
                out.append(s)
            if len(out) == k:
                break
        return out


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def group_counts(texts: list[str]) -> list[tuple[str, int]]:
    """Identical answers (ignoring case/punctuation) grouped, most frequent first."""
    groups: dict[str, list[str]] = {}
    for t in texts:
        groups.setdefault(_key(t), []).append(t)
    return sorted(((v[0], len(v)) for v in groups.values()), key=lambda x: -x[1])


def distinct_count(texts: list[str]) -> int:
    return len({_key(t) for t in texts})


def _norm(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("—", "-").replace("–", "-")
    return re.sub(r"\s+", "", s).lower()  # ignore all whitespace: link markup leaves stray spaces


def verify_quote(quote: str, source: str) -> bool:
    """Deterministic grounding check: is the quote verbatim in the source?"""
    q = _norm(quote).strip(".\"'…")
    return len(q) > 8 and q in _norm(source)
