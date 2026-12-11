"""Save the 3 less bland tagline ideas as a date-time-prefixed markdown file in output/."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

OUT_DIR = Path(__file__).parent / "output"
RESULTS_PATH = OUT_DIR / "results.jsonl"


def write_result(r: dict) -> Path:
    """Append one measured brief/tagline/score to the run history."""
    OUT_DIR.mkdir(exist_ok=True)
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "brief": r["brief"],
        "tagline": r["tagline"],
        "score": r["score"],
        "model": r["model"],
        "n": r["n"],
    }
    with RESULTS_PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return RESULTS_PATH


def write_ideas(r: dict) -> Path:
    OUT_DIR.mkdir(exist_ok=True)
    now = datetime.now()
    path = OUT_DIR / f"{now:%Y-%m-%d_%H-%M-%S}_less-bland-taglines.md"
    t = r["tagline_score"]

    L = [
        "# 3 less bland taglines",
        "",
        f"*{now:%Y-%m-%d %H:%M} · Bland-o-Meter · {r['model']} · based on "
        f"[The Decline of Deviance]({r['source_url']}) by Adam Mastroianni*",
        "",
        f"**Your idea:** \"{r['tagline']}\": blandness **{t['blandness']}/100**",
        "",
        f"**Brief:** {r['brief']}",
        "",
        f"**What AI writes by default** (same brief, {r['n']} fresh conversations): "
        + ", ".join(f"\"{txt}\" ({c}x)" for txt, c in r["groups"][:3]),
        "",
        "*Blandness: 100 = as typical as the AI's default answer, 0 = far away from it "
        "(measured with embeddings against the AI answers above).*",
    ]
    for i, idea in enumerate(r["ideas"], 1):
        m = idea["move"]
        L += [
            "",
            "---",
            "",
            f"## {i}. \"{idea['tagline']}\"",
            "",
            f"**Blandness: {idea['score']['blandness']}/100** (your idea: {t['blandness']})",
            "",
            f"**Article section:** {m['section'].title()}",
            "",
            f"**What became uniform:** {m['became_uniform']}",
            "",
            f"> \"{m['quote']}\"",
            f"> - Adam Mastroianni, *The Decline of Deviance* ({', '.join(m['paragraphs'])})",
            "",
            f"**The strategy:** {m['strategy']}",
            "",
            f"**How this tagline applies it:** {idea['how']}",
            "",
            "<details><summary>Article passage sent to the AI for this idea</summary>",
            "",
            idea["passage"],
            "",
            "</details>",
        ]
    L += [
        "",
        "---",
        "",
        f"*Method: each of the {r['n_moves']} article-based strategies in `data/moves.json` produced "
        f"{r['per_move']} candidate taglines; the least bland candidate per strategy was kept (below 5 counts as "
        f"off-brief and is dropped) and the 3 least bland ideas from 3 different article sections are shown. Quotes were checked word for word against the article: {r['quotes_ok']}.*",
    ]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path
