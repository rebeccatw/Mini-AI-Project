"""Load, clean and inspect the one source: "The Decline of Deviance" (Experimental History)."""
from __future__ import annotations

import re
from pathlib import Path

SOURCE_URL = "https://www.experimental-history.com/p/the-decline-of-deviance"
SOURCE_TITLE = "The Decline of Deviance - Adam Mastroianni, Experimental History (2025)"
DEFAULT_PATH = Path(__file__).parent / "data" / "the-decline-of-deviance.md"
MIN_USABLE_CHARS = 1_000


class SourceError(Exception):
    """Raised when the source is missing or has no usable text."""


def fetch_source(url: str = SOURCE_URL, path: Path = DEFAULT_PATH) -> Path:
    """Download the public article once and store it as clean markdown in data/."""
    import requests
    from bs4 import BeautifulSoup

    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise SourceError(f"Could not download the source from {url}: {exc}") from exc

    soup = BeautifulSoup(resp.text, "html.parser")
    body = soup.select_one("div.available-content") or soup.select_one("div.body")
    if body is None:
        raise SourceError("Downloaded page has no article body (layout changed?).")

    lines = []
    for el in body.find_all(["h1", "h2", "h3", "h4", "p", "blockquote"]):
        if el.find_parent("div", class_="footnote"):
            continue  # footnotes are side remarks; keep the main argument only
        text = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
        text = re.sub(r"\s+([,.;:!?’”)])", r"\1", text)  # undo spaces left by inline links
        if not text:
            continue
        lines.append(f"## {text}" if el.name in ("h1", "h2", "h3", "h4") else text)

    path.parent.mkdir(parents=True, exist_ok=True)
    header = f"<!-- source: {url} -->\n# {SOURCE_TITLE}\n\n"
    path.write_text(header + "\n\n".join(lines) + "\n", encoding="utf-8")
    return path


def load_source(path: Path = DEFAULT_PATH) -> str:
    if not path.exists():
        raise SourceError(
            f"Source file not found: {path}\n"
            f"Download it with: python -c 'import source_loader; source_loader.fetch_source()'"
        )
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S).strip()
    if len(text) < MIN_USABLE_CHARS:
        raise SourceError(
            f"Source {path.name} has only {len(text)} usable characters "
            f"(minimum {MIN_USABLE_CHARS}). Re-download it (see README)."
        )
    return text


def split_paragraphs(text: str) -> list[str]:
    """Paragraphs (headings included) - these become citable ids P1, P2, ..."""
    return [p.strip() for p in text.split("\n\n") if p.strip() and not p.startswith("# ")]


def inspect_source(text: str) -> dict:
    paras = split_paragraphs(text)
    return {
        "characters": len(text),
        "words": len(text.split()),
        "paragraphs": len(paras),
        "sections": [p[3:] for p in paras if p.startswith("## ")],
        "estimated_tokens": len(text) // 4,
    }


def select_context(text: str) -> str:
    """Direct injection: the whole article, with numbered paragraphs so answers can cite them."""
    return "\n\n".join(f"[P{i}] {p}" for i, p in enumerate(split_paragraphs(text), 1))
